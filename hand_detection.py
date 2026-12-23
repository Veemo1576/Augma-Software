import cv2
import mediapipe as mp
from mediapipe.tasks import python
import numpy as np
import os
import threading
import time
import config
from MenuUI import GestureMenu

#Look for the model next to this file so the script works from any folder
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hand_landmarker.task')

#How close the index and middle tips must be to count as together, as a fraction of hand size
TOGETHER_THRESHOLD = 0.3

#intialize mediapipe drawing objects
mp_drawing = mp.tasks.vision.drawing_utils
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing_styles = mp.tasks.vision.drawing_styles


#Work out what each finger is doing for one hand. Positions are 0-1 across the image
def analyze_hand(hand_landmarks):
    #Fingertip landmarks
    thumb_tip = hand_landmarks[4]
    index_tip = hand_landmarks[8]
    middle_tip = hand_landmarks[12]
    ring_tip = hand_landmarks[16]
    pinky_tip = hand_landmarks[20]

    #Middle joint (PIP) landmarks, used to tell if a finger is bent
    thumb_ip = hand_landmarks[3]
    index_pip = hand_landmarks[6]
    middle_pip = hand_landmarks[10]
    ring_pip = hand_landmarks[14]
    pinky_pip = hand_landmarks[18]

    #Wrist and middle knuckle, used to measure hand size
    wrist = hand_landmarks[0]
    middle_mcp = hand_landmarks[9]

    #y grows downward, so tip below its middle joint means the finger is down
    index_down = index_tip.y > index_pip.y
    middle_down = middle_tip.y > middle_pip.y

    #Fingers are together if their tips are close compared to the size of the hand,
    #so it works whether the hand is near or far from the camera
    hand_size = np.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y)
    tip_gap = np.hypot(index_tip.x - middle_tip.x, index_tip.y - middle_tip.y)
    fingers_together = tip_gap < TOGETHER_THRESHOLD * hand_size

    fingers_down = index_down and middle_down and fingers_together

    return {
        "fingertips": {"thumb": thumb_tip, "index": index_tip, "middle": middle_tip,
                       "ring": ring_tip, "pinky": pinky_tip},
        "joints": {"thumb": thumb_ip, "index": index_pip, "middle": middle_pip,
                   "ring": ring_pip, "pinky": pinky_pip},
        "index_tip": (index_tip.x, index_tip.y),
        "middle_tip": (middle_tip.x, middle_tip.y),
        "index_down": index_down,
        "middle_down": middle_down,
        "fingers_together": fingers_together,
        "fingers_down": fingers_down,
        "gap_ratio": tip_gap / hand_size if hand_size > 0 else 0.0,
    }


#Turn a MediaPipe result into a list of analyzed hands, skipping low-confidence ones
def read_hands(result):
    hands = []
    for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        score = handedness[0].score
        if score < config.MIN_HAND_SCORE:
            continue
        hand = analyze_hand(hand_landmarks)
        hand["label"] = handedness[0].category_name
        hand["score"] = score
        hand["landmarks"] = hand_landmarks
        hands.append(hand)
    return hands


#Fires once each time the pose is held long enough, then waits for the fingers to leave the pose
class PoseTrigger:
    def __init__(self, hold_ms, release_ms):
        self.hold_ms = hold_ms
        self.release_ms = release_ms
        self.armed = True
        self.pose_since = None
        self.release_since = None
        self.count = 0

    #Returns True on the update where the pose should trigger
    def update(self, pose_active, now_ms):
        if pose_active:
            self.release_since = None
            if self.pose_since is None:
                self.pose_since = now_ms
            if self.armed and now_ms - self.pose_since >= self.hold_ms:
                self.armed = False
                self.count += 1
                return True
        else:
            self.pose_since = None
            #A short release must last a moment too, so a flicker mid-pose doesn't re-arm it
            if not self.armed:
                if self.release_since is None:
                    self.release_since = now_ms
                if now_ms - self.release_since >= self.release_ms:
                    self.armed = True
        return False


#Reads the webcam and runs hand detection on a background thread so drawing never waits on it
class HandTracker:
    def __init__(self, camera_index=0):
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options, num_hands=2,
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            min_hand_detection_confidence=config.MIN_HAND_SCORE,
            min_hand_presence_confidence=config.MIN_HAND_SCORE,
            min_tracking_confidence=config.MIN_HAND_SCORE,
            result_callback=self.on_result)
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

        self.cap = cv2.VideoCapture(camera_index)
        #Keep only the newest frame so old frames don't pile up and cause delay
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lock = threading.Lock()
        self.frame = None
        self.result = None
        self.result_ms = None
        self.last_timestamp = 0
        self.tracking_fps = 0.0
        self.running = self.cap.isOpened()

        self.thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.thread.start()

    def capture_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.running = False
                break
            if config.MIRROR_CAMERA:
                frame = cv2.flip(frame, 1)
            with self.lock:
                self.frame = frame

            #Timestamps must always go up for live stream mode
            timestamp = max(int(time.monotonic() * 1000), self.last_timestamp + 1)
            self.last_timestamp = timestamp
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.detector.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)

    #MediaPipe calls this from its own thread when a frame has been processed
    def on_result(self, result, output_image, timestamp_ms):
        with self.lock:
            if self.result_ms is not None and timestamp_ms > self.result_ms:
                fps = 1000 / (timestamp_ms - self.result_ms)
                self.tracking_fps = self.tracking_fps * 0.9 + fps * 0.1
            self.result = result
            self.result_ms = timestamp_ms

    def latest(self):
        with self.lock:
            return self.frame, self.result, self.result_ms

    def close(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()
        self.detector.close()


#Draw landmarks on hand image using mediapipe drawing utils
def draw_skeleton(img, hands):
    for hand in hands:
        mp_drawing.draw_landmarks(
            img,
            hand["landmarks"],
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )


#Show the live finger values and pose state, turned on with config.DEBUG_OVERLAY
def draw_debug(img, hands, trigger, menu, render_fps, tracking_fps, result_ms):
    lines = [f"render {render_fps:.0f} fps   tracking {tracking_fps:.0f} fps"]
    if not hands:
        lines.append("no hand (or low confidence)")
    for hand in hands:
        yes_no = lambda value: "YES" if value else "no"
        lines.append(f"{hand['label']} hand  score {hand['score']:.2f}")
        lines.append(f"  index down {yes_no(hand['index_down'])}   middle down {yes_no(hand['middle_down'])}")
        lines.append(f"  gap {hand['gap_ratio']:.2f} / {TOGETHER_THRESHOLD}   together {yes_no(hand['fingers_together'])}"
                     f"   POSE {yes_no(hand['fingers_down'])}")

    held = 0 if trigger.pose_since is None or result_ms is None else result_ms - trigger.pose_since
    lines.append(f"pose active {'YES' if trigger.pose_since is not None else 'no'}   held {held} ms"
                 f"   armed {'yes' if trigger.armed else 'no'}   triggers {trigger.count}")
    lines.append(f"menu {menu.state}   hover {menu.hover_label or '-'}   dwell {menu.dwell_progress * 100:.0f}%")

    line_height = 22
    box_height = line_height * len(lines) + 12
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (560, 8 + box_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (16, 28 + i * line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 255, 200), 1, cv2.LINE_AA)


#Menu items as data. status can be text or a function that returns text, so it can show live values.
#desc is shown on the detail card
def build_menu_items(stats):
    def session_time():
        minutes = int((time.monotonic() - stats["start"]) // 60)
        return f"online {minutes}m"

    return [
        {"label": "Profile", "icon": "profile", "status": session_time, "desc": "Your account at a glance.", "children": [
            {"label": "Overview", "icon": "overview", "desc": "A summary of your profile and recent activity."},
            {"label": "Stats", "icon": "stats", "desc": "Numbers from this session."},
            {"label": "Achievements", "icon": "achievements", "desc": "Milestones you've unlocked."},
        ]},
        {"label": "Messages", "icon": "messages", "status": "inbox empty", "desc": "Conversations and contacts.", "children": [
            {"label": "Inbox", "icon": "inbox", "desc": "Messages sent to you."},
            {"label": "Friends", "icon": "friends", "desc": "People you've added."},
            {"label": "Requests", "icon": "requests", "desc": "Contact requests waiting for an answer."},
        ]},
        {"label": "Map", "icon": "map", "status": "no location", "desc": "Places around you.", "children": [
            {"label": "Nearby", "icon": "nearby", "desc": "Points of interest close by."},
            {"label": "Saved places", "icon": "saved", "desc": "Locations you've bookmarked."},
        ]},
        {"label": "Library", "icon": "library", "status": "2 sections", "desc": "Things you've stored.", "children": [
            {"label": "Items", "icon": "items", "desc": "Things you've collected."},
            {"label": "Files", "icon": "files", "desc": "Documents and media."},
        ]},
        {"label": "Settings", "icon": "settings", "status": lambda: f"{stats['fps']:.0f} fps", "desc": "Adjust how Augma works.", "children": [
            {"label": "Display", "icon": "display", "desc": "Brightness, size and layout."},
            {"label": "Sound", "icon": "sound", "desc": "Volume and audio cues."},
            {"label": "Privacy", "icon": "privacy", "desc": "Camera and data permissions."},
            {"label": "Sign out", "icon": "sign_out", "desc": "Leave this account on this device."},
        ]},
    ]


def main():
    tracker = HandTracker()
    stats = {"start": time.monotonic(), "fps": 0.0}
    menu = GestureMenu(build_menu_items(stats),
                       on_select=lambda path: print("Selected:", " > ".join(path)))
    trigger = PoseTrigger(config.POSE_HOLD_MS, config.POSE_RELEASE_MS)

    hands = []
    last_result_ms = None
    #Which hand opened the menu, so that hand is the pointer
    pointer_label = None
    frame_seconds = 1 / config.TARGET_FPS
    last_time = time.monotonic()

    while tracker.running:
        now = time.monotonic()
        dt = now - last_time
        last_time = now
        if dt > 0:
            stats["fps"] = stats["fps"] * 0.9 + (1 / dt) * 0.1

        frame, result, result_ms = tracker.latest()
        if frame is None:
            time.sleep(0.005)
            continue
        h, w = frame.shape[:2]

        #Only react to the pose when there's a new tracking result
        if result is not None and result_ms != last_result_ms:
            last_result_ms = result_ms
            hands = read_hands(result)
            #Missing or low-confidence data is ignored instead of counting as "not in the pose"
            if hands:
                pose_hands = [hand for hand in hands if hand["fingers_down"]]
                if trigger.update(bool(pose_hands), result_ms):
                    if menu.is_open:
                        menu.close(now)
                    else:
                        hand = pose_hands[0]
                        pointer_label = hand["label"]
                        anchor = ((hand["index_tip"][0] + hand["middle_tip"][0]) / 2 * w,
                                  (hand["index_tip"][1] + hand["middle_tip"][1]) / 2 * h)
                        menu.open(anchor, (w, h), now)

        #Old results mean the hand has been lost
        if result_ms is None or now * 1000 - result_ms > config.STALE_RESULT_MS:
            hands = []

        #Point with the index fingertip of the hand that opened the menu (or any hand if it's gone)
        pointer = None
        if hands:
            pointing_hand = next((hand for hand in hands if hand["label"] == pointer_label), hands[0])
            if not pointing_hand["fingers_down"]:
                pointer = (pointing_hand["index_tip"][0] * w, pointing_hand["index_tip"][1] * h)
        menu.update(now, pointer)

        img = frame.copy()
        if config.SHOW_HAND_SKELETON:
            draw_skeleton(img, hands)
        menu.draw(img, now)
        if config.DEBUG_OVERLAY:
            draw_debug(img, hands, trigger, menu, stats["fps"], tracker.tracking_fps, last_result_ms)
        cv2.imshow("Augma", img)

        #Wait out the rest of the frame so it runs at about TARGET_FPS
        wait_ms = max(1, int((frame_seconds - (time.monotonic() - now)) * 1000))
        key = cv2.waitKey(wait_ms)
        if key == 27: # "escape" key
            break

    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
