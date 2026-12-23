#Settings for hand tracking and the gesture menu

#Show live finger values and pose state on screen
DEBUG_OVERLAY = False
#Draw the hand skeleton on the camera image
SHOW_HAND_SKELETON = True
#Flip the camera like a mirror so pointing left moves left on screen
MIRROR_CAMERA = True

#Hands MediaPipe is less sure about than this (0-1) are ignored
MIN_HAND_SCORE = 0.6
#Tracking results older than this are treated as a lost hand
STALE_RESULT_MS = 250

#How long the index+middle pose must be held to open or close the menu
POSE_HOLD_MS = 150
#How long the fingers must be out of the pose before it can trigger again
POSE_RELEASE_MS = 100
#How long to point at a menu item to select it
DWELL_MS = 600

#Screen refresh rate the menu aims for (hand tracking runs separately at camera speed)
TARGET_FPS = 60

#Menu animation timings
RIPPLE_MS = 320
MENU_LEAD_MS = 90
STAGGER_MS = 40
UNFURL_MS = 420
SLIDE_MS = 360
COLLAPSE_MS = 140
CLOSE_MS = 180
