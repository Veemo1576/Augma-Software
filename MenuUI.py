import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import config

#Colors are BGR because that's the order OpenCV draws in
BASE = (247, 241, 233)     #frosted light panels (#e9f1f7)
HOVER = (26, 122, 255)     #orange for the item being pointed at (#ff7a1a)
TEXT = (69, 58, 47)        #dark slate text (#2f3a45)
MUTED = (148, 135, 122)    #softer text for statuses (#7a8794)
EDGE = (222, 210, 195)     #thin panel edges and background lines (#c3d2de)

#How strongly the base color covers the blurred camera image behind the panels (0 = clear, 1 = solid)
GLASS_TINT = 0.85

#Sizes at 1280x720. They're scaled to the camera's resolution
BUTTON_WIDTH = 160
BUTTON_HEIGHT = 54
BUTTON_SPACING = 62
ROW_WIDTH = 240
ROW_HEIGHT = 48
ROW_GAP = 4
CARD_WIDTH = 270
CARD_HEIGHT = 200
#Space between the buttons and the submenu, where the pointer notch sits
PANEL_GAP = 26
CARD_GAP = 14
#Small corner rounding so the panels read as rectangles
CORNER = 3
#Width of the colored stripe that marks the open button and the chosen row
STRIPE = 5
#Extra room around a button or row that still counts as pointing at it, for shaky tracking
HIT_MARGIN = 14
#Extra room to keep the current item highlighted, so it doesn't flicker between items
STICKY_MARGIN = 14
#Gap between the fingertips and the button column. It's bigger than the pointing
#reach (HIT_MARGIN) so releasing the pose doesn't start selecting a button
FINGER_GAP = 60
SCREEN_MARGIN = 12
#Opening effect: each button or row slides down out from behind the one above it
SLIDE_MS = 180
#Delay between one box starting to slide and the next one starting
STAGGER_MS = 60
#Font pixel height for each unit of text size, so sizes look about like OpenCV's font did
FONT_PX = 34


#One thing on screen: a button, a submenu row or the detail card
class Element:
    def __init__(self, kind, item, index, y=0.0, born=0.0):
        self.kind = kind  #"button", "row", "back" or "card"
        self.item = item
        self.index = index
        self.y = y  #center height for rows, top for the card
        self.born = born  #when it starts sliding into place


#A column of square buttons with a submenu list and a detail card beside it, controlled with hand tracking.
#items is a list of {"label", "status" (text or function), "desc", "children" (more items)}.
#play_sound is called with "open", "close", "hover", "select" or "back" so the menu can make sounds
class GestureMenu:
    def __init__(self, items, on_select=None, play_sound=None):
        self.items = items
        self.on_select = on_select
        self.play_sound = play_sound
        self.state = "closed"  #"closed" or "open"
        self.buttons = []
        self.rows = []
        self.cards = []
        self.parent = None  #the item whose submenu is showing, or None
        self.chosen = None  #the last submenu item selected, shown on the card
        self.hover = None
        self.hover_since = 0.0
        self.dwell_done = False
        self.pointer = None
        self.anchor = (0, 0)
        self.now = 0.0
        self.solid_cache = {}

    @property
    def is_open(self):
        return self.state == "open"

    @property
    def hover_label(self):
        return self.hover.item["label"] if self.hover else None

    @property
    def dwell_progress(self):
        if self.hover is None or self.dwell_done:
            return 0.0
        return min(1.0, (self.now - self.hover_since) * 1000 / config.DWELL_MS)

    #---------- Layout ----------

    def setup_layout(self, anchor, frame_size):
        w, h = frame_size
        s = min(w / 1280, h / 720)
        self.scale = s
        self.frame_h = h
        self.half_w = BUTTON_WIDTH * s / 2
        self.half_h = BUTTON_HEIGHT * s / 2
        self.spacing = BUTTON_SPACING * s
        self.row_w = ROW_WIDTH * s
        self.row_h = ROW_HEIGHT * s
        self.row_gap = ROW_GAP * s
        self.card_w = CARD_WIDTH * s
        self.card_h = CARD_HEIGHT * s
        self.margin = SCREEN_MARGIN * s

        #Open on whichever side of the fingertips needs the least moving to fit on screen
        reach = 2 * self.half_w + (PANEL_GAP + CARD_GAP) * s + self.row_w + self.card_w
        best = None
        for direction in (1, -1):
            near = anchor[0] + direction * FINGER_GAP * s
            far = near + direction * reach
            dx = fit_shift(min(near, far), max(near, far), w, self.margin)
            if best is None or abs(dx) < abs(best[1]):
                best = (direction, dx)
        self.direction, dx = best
        self.column_x = anchor[0] + self.direction * (FINGER_GAP * s + self.half_w) + dx

        column_h = self.spacing * (len(self.items) - 1) + 2 * self.half_h
        top = anchor[1] - column_h / 2
        top += fit_shift(top, top + column_h, h, self.margin)
        self.first_y = top + self.half_h

        #Only this area of the frame gets blended, which keeps drawing fast
        x_near = self.column_x - self.direction * (self.half_w + 8 * s)
        x_far = self.column_x + self.direction * (reach - self.half_w + 4 * s)
        ys = [top - 8 * s, top + column_h + 8 * s]
        for i, item in enumerate(self.items):
            if item.get("children"):
                rows_top = self.rows_top(i, len(item["children"]) + 1)
                ys += [rows_top, rows_top + self.rows_height(len(item["children"]) + 1)]
                card_top = self.card_top(i)
                ys += [card_top, card_top + self.card_h]
        x0 = min(x_near, x_far) - 4
        x1 = max(x_near, x_far) + 4
        y0 = min(ys) - 4
        y1 = max(ys) + 4
        self.roi = (max(0, int(x0)), max(0, int(y0)), min(w, int(x1) + 1), min(h, int(y1) + 1))

    def button_center(self, i):
        return (self.column_x, self.first_y + i * self.spacing)

    def button_rect(self, button):
        cx, cy = self.button_center(button.index)
        cy -= self.slide_offset(self.buttons, button.index, self.spacing)
        return cx - self.half_w, cy - self.half_h, cx + self.half_w, cy + self.half_h

    def rows_height(self, count):
        return count * self.row_h + (count - 1) * self.row_gap

    #Rows are centered on their button but kept on screen
    def rows_top(self, i, count):
        total = self.rows_height(count)
        top = self.button_center(i)[1] - total / 2
        return top + fit_shift(top, top + total, self.frame_h, self.margin)

    def card_top(self, i):
        top = self.button_center(i)[1] - self.card_h / 2
        return top + fit_shift(top, top + self.card_h, self.frame_h, self.margin)

    #Left and right edges of something that starts `start` away from the column center and is `width` wide
    def span(self, start, width):
        a = self.column_x + self.direction * start
        b = a + self.direction * width
        return min(a, b), max(a, b)

    def row_rect(self, row):
        x1, x2 = self.span(self.half_w + PANEL_GAP * self.scale, self.row_w)
        y = row.y - self.slide_offset(self.rows, row.index, self.row_h + self.row_gap)
        return x1, y - self.row_h / 2, x2, y + self.row_h / 2

    #---------- Opening effect ----------

    def slide_progress(self, element):
        return min(1.0, max(0.0, (self.now - element.born) * 1000 / SLIDE_MS))

    #How far above its resting place a box is. Each box hangs off the one above it,
    #so it's pulled up by every box above it that hasn't finished sliding
    def slide_offset(self, elements, index, step):
        return step * sum(1 - ease_out(self.slide_progress(e)) for e in elements[1:index + 1])

    #Whether a box has slid fully out from behind the one above it
    def revealed(self, elements, index, step, height):
        return index == 0 or step * ease_out(self.slide_progress(elements[index])) >= height

    def element_revealed(self, element):
        if element.kind == "button":
            return self.revealed(self.buttons, element.index, self.spacing, 2 * self.half_h)
        return self.revealed(self.rows, element.index, self.row_h + self.row_gap, self.row_h)

    def card_rect(self, card):
        start = self.half_w + (PANEL_GAP + CARD_GAP) * self.scale + self.row_w
        x1, x2 = self.span(start, self.card_w)
        return x1, card.y, x2, card.y + self.card_h

    #---------- Opening, closing and submenus ----------

    def sound(self, event):
        if self.play_sound:
            self.play_sound(event)

    def open(self, anchor, frame_size, now):
        self.sound("open")
        self.anchor = anchor
        self.now = now
        self.setup_layout(anchor, frame_size)
        self.state = "open"
        self.parent = None
        self.chosen = None
        self.rows = []
        self.cards = []
        self.reset_hover(now)

        #The top button shows right away and the rest slide down one after another
        self.buttons = [Element("button", item, i, born=now + max(0, i - 1) * STAGGER_MS / 1000)
                        for i, item in enumerate(self.items)]

    def close(self, now):
        if self.state != "open":
            return
        self.sound("close")
        self.state = "closed"
        self.reset_hover(now)
        self.parent = None
        self.chosen = None
        self.buttons, self.rows, self.cards = [], [], []

    def open_submenu(self, button, now):
        self.close_submenu(now)
        self.parent = button.item

        #Rows go beside the button, ending with Back
        entries = [(child, "row") for child in button.item["children"]]
        entries.append(({"label": "Back", "desc": "Close this list."}, "back"))
        top = self.rows_top(button.index, len(entries))
        for j, (child, kind) in enumerate(entries):
            y = top + self.row_h / 2 + j * (self.row_h + self.row_gap)
            self.rows.append(Element(kind, child, j, y, born=now + max(0, j - 1) * STAGGER_MS / 1000))

        self.cards = [Element("card", button.item, button.index, self.card_top(button.index))]

    def close_submenu(self, now):
        self.parent = None
        self.chosen = None
        self.rows = []
        self.cards = []

    def activate(self, element, now):
        if element.kind == "back":
            self.sound("back")
            self.close_submenu(now)
        elif element.kind == "button" and element.item is self.parent:
            #Choosing the open button again folds its list away
            self.sound("back")
            self.close_submenu(now)
        elif element.item.get("children"):
            self.sound("select")
            self.open_submenu(element, now)
        else:
            self.sound("select")
            self.chosen = element.item
            if self.on_select:
                path = [self.parent["label"]] if self.parent else []
                self.on_select(path + [element.item["label"]])

    #---------- Pointing and selecting ----------

    def reset_hover(self, now):
        self.hover = None
        self.hover_since = now
        self.dwell_done = False
        self.pointer = None

    #Call every frame. pointer is the index fingertip in pixels, or None if the hand is lost
    def update(self, now, pointer):
        self.now = now
        if self.state != "open":
            return

        #Lost hand: keep the menu open but cancel any selection in progress
        if pointer is None:
            self.reset_hover(now)
            return

        #Smooth out small jitters in the fingertip position
        if self.pointer is None:
            self.pointer = pointer
        else:
            self.pointer = (self.pointer[0] * 0.55 + pointer[0] * 0.45,
                            self.pointer[1] * 0.55 + pointer[1] * 0.45)

        target = self.hit_test(self.pointer)
        if target is not self.hover:
            if target is not None:
                self.sound("hover")
            self.hover = target
            self.hover_since = now
            self.dwell_done = False

        if self.hover and not self.dwell_done and (now - self.hover_since) * 1000 >= config.DWELL_MS:
            self.dwell_done = True
            self.activate(self.hover, now)

    #Which button or row the pointer is over, if any
    def hit_test(self, point):
        px, py = point
        best = None
        best_distance = None
        for element in self.buttons + self.rows:
            #Boxes still hidden behind the one above can't be pointed at
            if not self.element_revealed(element):
                continue
            if element.kind == "button":
                x1, y1, x2, y2 = self.button_rect(element)
            else:
                x1, y1, x2, y2 = self.row_rect(element)
            distance = math.hypot(max(x1 - px, 0, px - x2), max(y1 - py, 0, py - y2))

            reach = HIT_MARGIN * self.scale
            if element is self.hover:
                reach += STICKY_MARGIN * self.scale
            if distance <= reach and (best_distance is None or distance < best_distance):
                best, best_distance = element, distance
        return best

    #---------- Drawing ----------

    def draw(self, frame, now):
        if self.state == "closed" or not self.buttons:
            return
        x0, y0, x1, y1 = self.roi
        roi = frame[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]
        if rh == 0 or rw == 0:
            return
        s = self.scale
        corner = max(1, int(CORNER * s))
        line = max(1, int(round(1.2 * s)))
        stripe = max(2, int(STRIPE * s))

        #Rectangle in drawing-area coordinates
        def local(rect):
            return (int(rect[0]) - x0, int(rect[1]) - y0, int(rect[2]) - x0, int(rect[3]) - y0)

        #Masks saying how much of each layer covers each pixel (0-255)
        glass = np.zeros((rh, rw), np.uint8)
        edge = np.zeros((rh, rw), np.uint8)
        accent = np.zeros((rh, rw), np.uint8)

        #Drawn bottom to top so each box covers the one sliding out from under it
        for button in reversed(self.buttons):
            bx1, by1, bx2, by2 = local(self.button_rect(button))
            rounded_rect(glass, bx1, by1, bx2, by2, corner, 255)
            rounded_outline(edge, bx1, by1, bx2, by2, corner, 230, line)
            if button is self.hover:
                rounded_rect(accent, bx1, by1, bx2, by2, corner, 240)
            elif button.item is self.parent:
                #Stripe on the side facing the open list
                sx = bx2 - stripe if self.direction == 1 else bx1
                cv2.rectangle(accent, (sx, by1), (sx + stripe, by2), 255, -1)

        if self.parent is not None and self.rows:
            self.draw_notch(glass, edge, x0, y0)

        for row in reversed(self.rows):
            rx1, ry1, rx2, ry2 = local(self.row_rect(row))
            rounded_rect(glass, rx1, ry1, rx2, ry2, corner, 255)
            rounded_outline(edge, rx1, ry1, rx2, ry2, corner, 230, line)
            if row is self.hover:
                rounded_rect(accent, rx1, ry1, rx2, ry2, corner, 240)
            elif row.item is self.chosen:
                cv2.rectangle(accent, (rx1, ry1), (rx1 + stripe, ry2), 255, -1)

        for card in self.cards:
            cx1, cy1, cx2, cy2 = local(self.card_rect(card))
            rounded_rect(glass, cx1, cy1, cx2, cy2, corner, 255)
            rounded_outline(edge, cx1, cy1, cx2, cy2, corner, 230, line)
            #Orange strip along the top of the card
            cv2.rectangle(accent, (cx1, cy1), (cx2, cy1 + stripe), 255, -1)

        #Blur the camera behind the panels. Shrinking first makes the blur much cheaper
        small = cv2.resize(roi, (max(1, rw // 4), max(1, rh // 4)), interpolation=cv2.INTER_LINEAR)
        small = cv2.GaussianBlur(small, (0, 0), 2.5)
        blurred = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
        panel = cv2.addWeighted(blurred, 1 - GLASS_TINT, self.solid(BASE, rh, rw), GLASS_TINT, 0)

        out = blend(panel, roi, glass)
        out = blend(self.solid(EDGE, rh, rw), out, edge)
        out = blend(self.solid(HOVER, rh, rw), out, accent)
        roi[:] = out

        #Labels wait until their box is out from behind the one above
        for button in self.buttons:
            if self.element_revealed(button):
                self.draw_button_details(frame, button)
        for row in self.rows:
            if self.element_revealed(row):
                self.draw_row_details(frame, row)
        for card in self.cards:
            self.draw_card_details(frame, card)

        if self.state == "open" and self.pointer is not None:
            px, py = int(self.pointer[0]), int(self.pointer[1])
            cv2.circle(frame, (px, py), max(3, int(6 * s)), HOVER, max(1, int(2 * s)), cv2.LINE_AA)

    #Small triangle on the submenu pointing back at the button it belongs to
    def draw_notch(self, glass, edge, x0, y0):
        rows = self.rows
        index = self.items.index(self.parent)
        top = rows[0].y - self.row_h / 2 + self.row_h * 0.3
        bottom = rows[-1].y + self.row_h / 2 - self.row_h * 0.3
        y = min(max(self.button_center(index)[1], top), bottom)
        base = self.column_x + self.direction * (self.half_w + PANEL_GAP * self.scale)
        tip = self.column_x + self.direction * (self.half_w + 8 * self.scale)
        half = 9 * self.scale
        points = np.array([[base - x0, y - half - y0], [tip - x0, y - y0], [base - x0, y + half - y0]], np.int32)
        cv2.fillPoly(glass, [points], 255, cv2.LINE_AA)
        cv2.polylines(edge, [points], False, 230, max(1, int(round(1.2 * self.scale))), cv2.LINE_AA)

    def draw_button_details(self, frame, button):
        s = self.scale
        x1, y1, x2, y2 = self.button_rect(button)
        cy = (y1 + y2) / 2
        hovered = button is self.hover
        thickness = max(1, int(round(1.6 * s)))

        #The label sits inside the button
        put_text(frame, button.item["label"], (x1 + 18 * s, cy), 0.56 * s, BASE if hovered else TEXT, thickness, "left")

        if hovered and not self.dwell_done:
            self.draw_progress(frame, (x1, y1, x2, y2))

    def draw_row_details(self, frame, row):
        s = self.scale
        x1, y1, x2, y2 = self.row_rect(row)
        cy = (y1 + y2) / 2
        lit = row is self.hover
        thickness = max(1, int(round(1.5 * s)))
        put_text(frame, row.item["label"], (x1 + 18 * s, cy), 0.56 * s, BASE if lit else TEXT, thickness, "left")

        status = row.item.get("status")
        if callable(status):
            status = status()
        if status:
            put_text(frame, str(status), (x2 - 12 * s, cy), 0.4 * s, BASE if lit else MUTED, 1, "right")

        if row is self.hover and not self.dwell_done:
            self.draw_progress(frame, (x1, y1, x2, y2))

    #The card describes what you're pointing at, or the last thing you chose, or the open button
    def draw_card_details(self, frame, card):
        s = self.scale
        item = card.item
        if self.hover is not None and self.hover.kind in ("row", "back"):
            item = self.hover.item
        elif self.chosen is not None:
            item = self.chosen

        x1, y1, x2, y2 = self.card_rect(card)
        pad = 16 * s
        top = y1 + STRIPE * s
        thickness = max(1, int(round(1.6 * s)))
        put_text(frame, item["label"], (x1 + pad, top + pad + 14 * s), 0.7 * s, TEXT, thickness, "left")
        divider_y = int(top + pad + 38 * s)
        cv2.line(frame, (int(x1 + pad), divider_y), (int(x2 - pad), divider_y), EDGE, 1, cv2.LINE_AA)

        y = divider_y + 24 * s
        status = item.get("status")
        if callable(status):
            status = status()
        if status:
            put_text(frame, str(status), (x1 + pad, y), 0.45 * s, MUTED, 1, "left")
            y += 24 * s
        for text in wrap_text(item.get("desc", ""), 0.48 * s, x2 - x1 - 2 * pad):
            if y > y2 - pad:
                break
            put_text(frame, text, (x1 + pad, y), 0.48 * s, TEXT, 1, "left")
            y += 22 * s

    #Bar along the bottom of the hovered button or row that fills up while pointing at it
    def draw_progress(self, frame, rect):
        s = self.scale
        x1, y1, x2, y2 = rect
        inset = 6 * s
        bar_y1 = int(y2 - inset - 3 * s)
        bar_y2 = int(y2 - inset)
        cv2.rectangle(frame, (int(x1 + inset), bar_y2), (int(x2 - inset), bar_y2), BASE, 1)
        progress = self.dwell_progress
        if progress > 0:
            fill_x = int(x1 + inset + (x2 - x1 - 2 * inset) * progress)
            cv2.rectangle(frame, (int(x1 + inset), bar_y1), (fill_x, bar_y2), BASE, -1)

    #A block of one color the size of the drawing area, kept so it isn't rebuilt every frame
    def solid(self, color, h, w):
        key = (color, h, w)
        if key not in self.solid_cache:
            self.solid_cache = {k: v for k, v in self.solid_cache.items() if k[1:] == (h, w)}
            self.solid_cache[key] = np.full((h, w, 3), color, np.uint8)
        return self.solid_cache[key]


#How far to move a span so it's fully inside 0..size
def fit_shift(low, high, size, margin):
    if high - low > size - 2 * margin or low < margin:
        return margin - low
    if high > size - margin:
        return size - margin - high
    return 0


#Starts fast and settles gently into place (0-1 in, 0-1 out)
def ease_out(t):
    return 1 - (1 - t) ** 3


#Mix top over bottom, using mask (0-255) for how much of top shows at each pixel
def blend(top, bottom, mask):
    if not mask.any():
        return bottom
    weight = cv2.multiply(mask, 1 / 255, dtype=cv2.CV_32F)
    return cv2.blendLinear(top, bottom, weight, 1 - weight)


#Draw a filled rectangle with slightly rounded corners
def rounded_rect(img, x1, y1, x2, y2, r, color):
    r = max(1, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1, cv2.LINE_AA)
    for cx, cy in [(x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)]:
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


#Draw the outline of a rectangle with slightly rounded corners
def rounded_outline(img, x1, y1, x2, y2, r, color, thickness=1):
    r = max(1, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)


#Split text into lines that fit within width pixels
def wrap_text(text, size, width):
    lines = []
    current = ""
    for word in text.split():
        attempt = f"{current} {word}".strip()
        if text_width(attempt, size, 1) <= width or not current:
            current = attempt
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


fonts = {}
text_masks = {}


#The menu font at a text size, or None if the font files can't be loaded.
#Thick text uses the bold font
def get_font(size, thickness):
    key = (max(6, round(size * FONT_PX)), thickness >= 2)
    if key not in fonts:
        try:
            fonts[key] = ImageFont.truetype(config.FONT_BOLD if key[1] else config.FONT_REGULAR, key[0])
        except OSError:
            fonts[key] = None
    return fonts[key]


def text_width(text, size, thickness):
    font = get_font(size, thickness)
    if font is None:
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thickness)[0][0]
    return font.getlength(text)


#Coverage mask (0-1) of some text, and where its top left sits relative to the start of its baseline.
#Kept so the same text isn't drawn again every frame
def text_mask(text, font):
    key = (text, id(font))
    if key not in text_masks:
        if len(text_masks) > 512:
            text_masks.clear()
        left, top, right, bottom = font.getbbox(text, anchor="ls")
        image = Image.new("L", (max(1, right - left), max(1, bottom - top)), 0)
        ImageDraw.Draw(image).text((-left, -top), text, font=font, fill=255, anchor="ls")
        text_masks[key] = (np.asarray(image, np.float32)[..., None] / 255, left, top)
    return text_masks[key]


#Draw text with its middle on the given point's height, lined up to the left or right of it
def put_text(frame, text, point, size, color, thickness, align):
    font = get_font(size, thickness)
    if font is None:
        hershey = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), _ = cv2.getTextSize(text, hershey, size, thickness)
        x = point[0] if align == "left" else point[0] - text_w
        y = point[1] + text_h / 2
        cv2.putText(frame, text, (int(x), int(y)), hershey, size, color, thickness, cv2.LINE_AA)
        return

    #Center on the height of a capital letter so every line sits the same way
    cap_top = font.getbbox("H", anchor="ls")[1]
    x = point[0] if align == "left" else point[0] - font.getlength(text)
    baseline = point[1] - cap_top / 2
    mask, left, top = text_mask(text, font)
    x1, y1 = int(round(x)) + left, int(round(baseline)) + top
    x2, y2 = x1 + mask.shape[1], y1 + mask.shape[0]

    #Clip to the frame
    fx1, fy1 = max(0, x1), max(0, y1)
    fx2, fy2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if fx1 >= fx2 or fy1 >= fy2:
        return
    alpha = mask[fy1 - y1:fy2 - y1, fx1 - x1:fx2 - x1]
    region = frame[fy1:fy2, fx1:fx2]
    region[:] = (region * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)

