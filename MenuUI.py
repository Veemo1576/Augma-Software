import math
import cv2
import numpy as np
import config

#Colors are BGR because that's the order OpenCV draws in
BASE = (247, 241, 233)     #frosted light panels (#e9f1f7)
HOVER = (26, 122, 255)     #orange for the item being pointed at (#ff7a1a)
TEXT = (69, 58, 47)        #dark slate text and icons (#2f3a45)
MUTED = (148, 135, 122)    #softer text for statuses (#7a8794)
EDGE = (222, 210, 195)     #thin panel edges and background lines (#c3d2de)

#How strongly the base color covers the blurred camera image behind the panels (0 = clear, 1 = solid)
GLASS_TINT = 0.85
#How bright the drifting lines behind the menu are
RIPPLE_STRENGTH = 0.22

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
OPEN_RIPPLE_SIZE = 130


#Light spring: overshoots a little then settles at 1
def spring(t):
    if t >= 1:
        return 1.0
    return 1 - math.exp(-6 * t) * math.cos(7 * t)


def ease_in(t):
    return t * t * t


def ease_out(t):
    return 1 - (1 - t) ** 3


#A value that animates from where it is now to a new target
class Tween:
    def __init__(self, value):
        self.value = value
        self.start = value
        self.end = value
        self.t0 = 0.0
        self.duration = 0.0
        self.ease = spring

    def to(self, end, now, duration_ms, delay_ms=0, ease=spring):
        self.start = self.value
        self.end = end
        self.t0 = now + delay_ms / 1000
        self.duration = duration_ms / 1000
        self.ease = ease

    def update(self, now):
        if self.duration <= 0:
            self.value = self.end
            return
        t = (now - self.t0) / self.duration
        if t > 0:
            self.value = self.start + (self.end - self.start) * self.ease(min(t, 1.0))

    def done(self, now):
        return now >= self.t0 + self.duration


#One thing on screen: a square button, a submenu row or the detail card.
#appear goes from 0 (hidden) to 1 (fully shown) and drives its animation
class Element:
    def __init__(self, kind, item, index, y=0.0):
        self.kind = kind  #"button", "row", "back" or "card"
        self.item = item
        self.index = index
        self.y = y  #center height for rows, top for the card
        self.appear = Tween(0.0)
        self.removing = False
        self.flash_until = 0.0

    @property
    def alpha(self):
        return max(0.0, min(1.0, self.appear.value * 2))


#A column of square buttons with a submenu list and a detail card beside it, controlled with hand tracking.
#items is a list of {"label", "icon", "status" (text or function), "desc", "children" (more items)}
class GestureMenu:
    def __init__(self, items, on_select=None):
        self.items = items
        self.on_select = on_select
        self.state = "closed"  #"closed", "open" or "closing"
        self.buttons = []
        self.rows = []
        self.cards = []
        self.parent = None  #the item whose submenu is showing, or None
        self.chosen = None  #the last submenu item selected, shown on the card
        self.hover = None
        self.hover_since = 0.0
        self.dwell_done = False
        self.pointer = None
        self.ripple_start = -10.0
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

    def elements(self):
        return self.buttons + self.rows + self.cards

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
        ripple = OPEN_RIPPLE_SIZE * s + 4
        x0 = min(x_near, x_far, anchor[0] - ripple) - 4
        x1 = max(x_near, x_far, anchor[0] + ripple) + 4
        y0 = min(min(ys), anchor[1] - ripple) - 4
        y1 = max(max(ys), anchor[1] + ripple) + 4
        self.roi = (max(0, int(x0)), max(0, int(y0)), min(w, int(x1) + 1), min(h, int(y1) + 1))

    def button_center(self, i):
        return (self.column_x, self.first_y + i * self.spacing)

    #Rectangle of a button, which grows in as it appears
    def button_rect(self, button):
        cx, cy = self.button_center(button.index)
        grow = max(0.0, button.appear.value)
        return cx - self.half_w * grow, cy - self.half_h * grow, cx + self.half_w * grow, cy + self.half_h * grow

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

    #Rectangle of a row, slid slightly toward the buttons while it appears
    def row_rect(self, row):
        slide = (1 - row.appear.value) * 30 * self.scale
        x1, x2 = self.span(self.half_w + PANEL_GAP * self.scale - slide, self.row_w)
        return x1, row.y - self.row_h / 2, x2, row.y + self.row_h / 2

    def card_rect(self, card):
        slide = (1 - card.appear.value) * 24 * self.scale
        start = self.half_w + (PANEL_GAP + CARD_GAP) * self.scale + self.row_w - slide
        x1, x2 = self.span(start, self.card_w)
        return x1, card.y, x2, card.y + self.card_h

    #---------- Opening, closing and submenus ----------

    def open(self, anchor, frame_size, now):
        self.anchor = anchor
        self.setup_layout(anchor, frame_size)
        self.state = "open"
        self.parent = None
        self.chosen = None
        self.rows = []
        self.cards = []
        self.reset_hover(now)
        self.ripple_start = now

        #The ripple goes first, then each button pops in a little after the one above it
        self.buttons = []
        for i, item in enumerate(self.items):
            button = Element("button", item, i)
            button.appear.to(1.0, now, config.UNFURL_MS, config.MENU_LEAD_MS + i * config.STAGGER_MS)
            self.buttons.append(button)

    def close(self, now):
        if self.state != "open":
            return
        self.state = "closing"
        self.reset_hover(now)

        #Card and rows fold away first, then the buttons from the bottom up, all within CLOSE_MS
        order = self.cards + self.rows[::-1] + self.buttons[::-1]
        stagger = min(15, config.CLOSE_MS * 0.4 / max(1, len(order) - 1))
        duration = config.CLOSE_MS - stagger * (len(order) - 1)
        for i, element in enumerate(order):
            element.appear.to(0.0, now, duration, i * stagger, ease_in)

    def open_submenu(self, button, now):
        switching = self.parent is not None
        self.close_submenu(now)
        self.parent = button.item

        #Rows flow out from beside the button one after another, ending with Back
        entries = [(child, "row") for child in button.item["children"]]
        entries.append(({"label": "Back", "icon": "back", "desc": "Close this list."}, "back"))
        top = self.rows_top(button.index, len(entries))
        lead = config.COLLAPSE_MS if switching else 0
        for j, (child, kind) in enumerate(entries):
            row = Element(kind, child, j, top + self.row_h / 2 + j * (self.row_h + self.row_gap))
            row.appear.to(1.0, now, config.UNFURL_MS, lead + j * config.STAGGER_MS)
            self.rows.append(row)

        card = Element("card", button.item, button.index, self.card_top(button.index))
        card.appear.to(1.0, now, config.SLIDE_MS, lead + 2 * config.STAGGER_MS)
        self.cards.append(card)

    def close_submenu(self, now):
        self.parent = None
        self.chosen = None
        for element in self.rows + self.cards:
            if not element.removing:
                element.removing = True
                element.appear.to(0.0, now, config.COLLAPSE_MS, ease=ease_in)

    def activate(self, element, now):
        if element.kind == "back":
            self.close_submenu(now)
        elif element.kind == "button" and element.item is self.parent:
            #Choosing the open button again folds its list away
            self.close_submenu(now)
        elif element.item.get("children"):
            self.open_submenu(element, now)
        else:
            element.flash_until = now + 0.3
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
        for element in self.elements():
            element.appear.update(now)
        done = lambda element: element.removing and element.appear.done(now)
        self.rows = [row for row in self.rows if not done(row)]
        self.cards = [card for card in self.cards if not done(card)]

        if self.state == "closing":
            if all(element.appear.done(now) for element in self.elements()):
                self.state = "closed"
                self.buttons, self.rows, self.cards = [], [], []
            return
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
            if element.removing or element.appear.value < 0.95:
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

        visible = max(button.alpha for button in self.buttons)
        self.draw_ripples(edge, now, visible, x0, y0)

        for button in self.buttons:
            alpha = button.alpha
            if alpha <= 0:
                continue
            bx1, by1, bx2, by2 = local(self.button_rect(button))
            rounded_rect(glass, bx1, by1, bx2, by2, corner, int(255 * alpha))
            rounded_outline(edge, bx1, by1, bx2, by2, corner, int(230 * alpha), line)
            if button is self.hover:
                rounded_rect(accent, bx1, by1, bx2, by2, corner, int(240 * alpha))
            elif button.item is self.parent:
                #Stripe on the side facing the open list
                sx = bx2 - stripe if self.direction == 1 else bx1
                cv2.rectangle(accent, (sx, by1), (sx + stripe, by2), int(255 * alpha), -1)

        rows_alpha = max([row.alpha for row in self.rows if not row.removing] or [0])
        if self.parent is not None and rows_alpha > 0:
            self.draw_notch(glass, edge, rows_alpha, x0, y0)

        for row in self.rows:
            alpha = row.alpha
            if alpha <= 0:
                continue
            rx1, ry1, rx2, ry2 = local(self.row_rect(row))
            rounded_rect(glass, rx1, ry1, rx2, ry2, corner, int(255 * alpha))
            rounded_outline(edge, rx1, ry1, rx2, ry2, corner, int(230 * alpha), line)
            if row is self.hover or now < row.flash_until:
                rounded_rect(accent, rx1, ry1, rx2, ry2, corner, int(255 * alpha if now < row.flash_until else 240 * alpha))
            elif row.item is self.chosen:
                cv2.rectangle(accent, (rx1, ry1), (rx1 + stripe, ry2), int(255 * alpha), -1)

        for card in self.cards:
            alpha = card.alpha
            if alpha <= 0:
                continue
            cx1, cy1, cx2, cy2 = local(self.card_rect(card))
            rounded_rect(glass, cx1, cy1, cx2, cy2, corner, int(255 * alpha))
            rounded_outline(edge, cx1, cy1, cx2, cy2, corner, int(230 * alpha), line)
            #Orange strip along the top of the card
            cv2.rectangle(accent, (cx1, cy1), (cx2, cy1 + stripe), int(255 * alpha), -1)

        #Blur the camera behind the panels. Shrinking first makes the blur much cheaper
        small = cv2.resize(roi, (max(1, rw // 4), max(1, rh // 4)), interpolation=cv2.INTER_LINEAR)
        small = cv2.GaussianBlur(small, (0, 0), 2.5)
        blurred = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
        panel = cv2.addWeighted(blurred, 1 - GLASS_TINT, self.solid(BASE, rh, rw), GLASS_TINT, 0)

        out = blend(panel, roi, glass)
        out = blend(self.solid(EDGE, rh, rw), out, edge)
        out = blend(self.solid(HOVER, rh, rw), out, accent)
        roi[:] = out

        for button in self.buttons:
            self.draw_button_details(frame, button)
        for row in self.rows:
            self.draw_row_details(frame, row, now)
        for card in self.cards:
            self.draw_card_details(frame, card)

        if self.state == "open" and self.pointer is not None:
            px, py = int(self.pointer[0]), int(self.pointer[1])
            cv2.circle(frame, (px, py), max(3, int(6 * s)), HOVER, max(1, int(2 * s)), cv2.LINE_AA)

    #Small triangle on the submenu pointing back at the button it belongs to
    def draw_notch(self, glass, edge, alpha, x0, y0):
        rows = [row for row in self.rows if not row.removing]
        index = self.items.index(self.parent)
        top = rows[0].y - self.row_h / 2 + self.row_h * 0.3
        bottom = rows[-1].y + self.row_h / 2 - self.row_h * 0.3
        y = min(max(self.button_center(index)[1], top), bottom)
        base = self.column_x + self.direction * (self.half_w + PANEL_GAP * self.scale)
        tip = self.column_x + self.direction * (self.half_w + 8 * self.scale)
        half = 9 * self.scale
        points = np.array([[base - x0, y - half - y0], [tip - x0, y - y0], [base - x0, y + half - y0]], np.int32)
        cv2.fillPoly(glass, [points], int(255 * alpha), cv2.LINE_AA)
        cv2.polylines(edge, [points], False, int(230 * alpha), max(1, int(round(1.2 * self.scale))), cv2.LINE_AA)

    def draw_button_details(self, frame, button):
        if button.appear.value < 0.5:
            return
        s = self.scale
        x1, y1, x2, y2 = self.button_rect(button)
        cy = (y1 + y2) / 2
        hovered = button is self.hover
        if hovered:
            icon_color = BASE
        elif button.item is self.parent:
            icon_color = HOVER
        else:
            icon_color = TEXT
        thickness = max(1, int(round(1.6 * s)))

        #Icon and label sit inside the button
        icon_x = x1 + 26 * s
        draw_icon(frame, button.item.get("icon"), int(icon_x), int(cy), 11 * s, icon_color, thickness)
        put_text(frame, button.item["label"], (x1 + 50 * s, cy), 0.56 * s, BASE if hovered else TEXT, thickness, "left")

        if hovered and not self.dwell_done:
            self.draw_progress(frame, (x1, y1, x2, y2))

    def draw_row_details(self, frame, row, now):
        if row.appear.value < 0.5:
            return
        s = self.scale
        x1, y1, x2, y2 = self.row_rect(row)
        cy = (y1 + y2) / 2
        lit = row is self.hover or now < row.flash_until
        thickness = max(1, int(round(1.5 * s)))

        if lit:
            icon_color = BASE
        elif row.item is self.chosen:
            icon_color = HOVER
        else:
            icon_color = TEXT
        icon_x = x1 + 26 * s
        draw_icon(frame, row.item.get("icon"), int(icon_x), int(cy), 10 * s, icon_color, thickness)
        put_text(frame, row.item["label"], (x1 + 48 * s, cy), 0.56 * s, BASE if lit else TEXT, thickness, "left")

        status = row.item.get("status")
        if callable(status):
            status = status()
        if status:
            put_text(frame, str(status), (x2 - 12 * s, cy), 0.4 * s, BASE if lit else MUTED, 1, "right")

        if row is self.hover and not self.dwell_done:
            self.draw_progress(frame, (x1, y1, x2, y2))

    #The card describes what you're pointing at, or the last thing you chose, or the open button
    def draw_card_details(self, frame, card):
        if card.appear.value < 0.5 or card.removing:
            return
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
        draw_icon(frame, item.get("icon"), int(x1 + pad + 14 * s), int(top + pad + 14 * s), 14 * s, HOVER, thickness)
        put_text(frame, item["label"], (x1 + pad + 38 * s, top + pad + 14 * s), 0.7 * s, TEXT, thickness, "left")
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

    #Faint rectangles drifting slowly outward behind the menu, plus the one that spreads from the fingertips on open
    def draw_ripples(self, mask, now, visible, x0, y0):
        s = self.scale
        thickness = max(1, int(s))
        mid_x = self.column_x - x0
        mid_y = self.first_y + self.spacing * (len(self.items) - 1) / 2 - y0
        spacing = 44 * s
        inner = self.spacing * 2
        span = spacing * 6
        drift = (now * 14 * s) % spacing
        for k in range(7):
            size = inner + k * spacing + drift
            #Fade the lines in and out at the ends so they don't pop
            fade = math.sin(math.pi * min(1.0, (size - inner) / span))
            value = int(255 * RIPPLE_STRENGTH * visible * max(0.0, fade))
            if value > 0:
                cv2.rectangle(mask, (int(mid_x - size * 1.3), int(mid_y - size)),
                              (int(mid_x + size * 1.3), int(mid_y + size)), value, thickness, cv2.LINE_AA)

        age = (now - self.ripple_start) * 1000
        if self.state == "open" and age < config.RIPPLE_MS:
            ax, ay = self.anchor[0] - x0, self.anchor[1] - y0
            for ring in range(2):
                p = (age - ring * 80) / (config.RIPPLE_MS - 80)
                if 0 < p < 1:
                    size = ease_out(p) * OPEN_RIPPLE_SIZE * s
                    cv2.rectangle(mask, (int(ax - size), int(ay - size)), (int(ax + size), int(ay + size)),
                                  int(230 * (1 - p)), max(1, int(2 * s)), cv2.LINE_AA)


#How far to move a span so it's fully inside 0..size
def fit_shift(low, high, size, margin):
    if high - low > size - 2 * margin or low < margin:
        return margin - low
    if high > size - margin:
        return size - margin - high
    return 0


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
        if cv2.getTextSize(attempt, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0] <= width or not current:
            current = attempt
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


#Draw text with its middle on the given point's height, lined up to the left or right of it
def put_text(frame, text, point, size, color, thickness, align):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), _ = cv2.getTextSize(text, font, size, thickness)
    x = point[0] if align == "left" else point[0] - text_w
    y = point[1] + text_h / 2
    cv2.putText(frame, text, (int(x), int(y)), font, size, color, thickness, cv2.LINE_AA)


#Line icons drawn from simple shapes. Coordinates are -1 to 1 around the icon's center
def draw_icon(img, name, cx, cy, size, color, thickness):
    def p(x, y):
        return (int(cx + x * size), int(cy + y * size))

    def lines(*points, closed=False):
        pts = np.array([p(x, y) for x, y in points], np.int32)
        cv2.polylines(img, [pts], closed, color, thickness, cv2.LINE_AA)

    def circle(x, y, r):
        cv2.circle(img, p(x, y), max(1, int(r * size)), color, thickness, cv2.LINE_AA)

    def arc(x, y, rx, ry, start, end):
        cv2.ellipse(img, p(x, y), (max(1, int(rx * size)), max(1, int(ry * size))), 0, start, end,
                    color, thickness, cv2.LINE_AA)

    if name == "profile":
        circle(0, -0.35, 0.35)
        arc(0, 0.85, 0.75, 0.6, 180, 360)
    elif name == "messages":
        lines((-0.9, -0.7), (0.9, -0.7), (0.9, 0.4), (-0.15, 0.4), (-0.55, 0.85), (-0.5, 0.4), (-0.9, 0.4), closed=True)
        lines((-0.5, -0.25), (0.5, -0.25))
        lines((-0.5, 0.05), (0.2, 0.05))
    elif name == "map":
        lines((-0.9, -0.6), (-0.3, -0.85), (0.3, -0.6), (0.9, -0.85), (0.9, 0.6), (0.3, 0.85),
              (-0.3, 0.6), (-0.9, 0.85), closed=True)
        lines((-0.3, -0.85), (-0.3, 0.6))
        lines((0.3, -0.6), (0.3, 0.85))
    elif name == "library":
        lines((-0.85, -0.7), (-0.45, -0.7), (-0.45, 0.85), (-0.85, 0.85), closed=True)
        lines((-0.3, -0.9), (0.1, -0.9), (0.1, 0.85), (-0.3, 0.85), closed=True)
        lines((0.3, -0.6), (0.62, -0.72), (0.95, 0.7), (0.62, 0.82), closed=True)
    elif name == "settings":
        for y, knob in ((-0.6, 0.35), (0, -0.4), (0.6, 0.1)):
            lines((-0.9, y), (0.9, y))
            circle(knob, y, 0.2)
    elif name == "overview":
        arc(0, 0, 0.95, 0.55, 0, 360)
        circle(0, 0, 0.25)
    elif name == "stats":
        lines((-0.9, 0.85), (0.9, 0.85))
        lines((-0.55, 0.85), (-0.55, 0.1))
        lines((0, 0.85), (0, -0.75))
        lines((0.55, 0.85), (0.55, -0.25))
    elif name == "achievements":
        circle(0, 0.3, 0.5)
        lines((-0.45, -0.9), (-0.15, -0.15))
        lines((0.45, -0.9), (0.15, -0.15))
    elif name == "inbox":
        lines((-0.9, 0.05), (-0.45, -0.75), (0.45, -0.75), (0.9, 0.05), (0.9, 0.75), (-0.9, 0.75), closed=True)
        lines((-0.9, 0.05), (-0.35, 0.05), (-0.2, 0.3), (0.2, 0.3), (0.35, 0.05), (0.9, 0.05))
    elif name == "friends":
        circle(-0.4, -0.35, 0.28)
        arc(-0.4, 0.75, 0.55, 0.55, 180, 360)
        circle(0.45, -0.45, 0.24)
        arc(0.45, 0.55, 0.45, 0.5, 200, 360)
    elif name == "requests":
        circle(-0.25, -0.35, 0.32)
        arc(-0.25, 0.8, 0.62, 0.6, 180, 360)
        lines((0.55, -0.5), (0.55, 0.1))
        lines((0.25, -0.2), (0.85, -0.2))
    elif name == "nearby":
        circle(0, 0, 0.18)
        circle(0, 0, 0.55)
        arc(0, 0, 0.92, 0.92, 200, 340)
    elif name == "saved":
        lines((-0.55, -0.9), (0.55, -0.9), (0.55, 0.9), (0, 0.45), (-0.55, 0.9), closed=True)
    elif name == "items":
        lines((0, -0.9), (0.8, -0.45), (0.8, 0.45), (0, 0.9), (-0.8, 0.45), (-0.8, -0.45), closed=True)
        lines((-0.8, -0.45), (0, 0), (0.8, -0.45))
        lines((0, 0), (0, 0.9))
    elif name == "files":
        lines((-0.6, -0.9), (0.25, -0.9), (0.65, -0.5), (0.65, 0.9), (-0.6, 0.9), closed=True)
        lines((0.25, -0.9), (0.25, -0.5), (0.65, -0.5))
        lines((-0.3, 0.1), (0.35, 0.1))
        lines((-0.3, 0.45), (0.35, 0.45))
    elif name == "display":
        lines((-0.9, -0.7), (0.9, -0.7), (0.9, 0.4), (-0.9, 0.4), closed=True)
        lines((0, 0.4), (0, 0.8))
        lines((-0.4, 0.85), (0.4, 0.85))
    elif name == "sound":
        lines((-0.9, -0.3), (-0.5, -0.3), (0, -0.75), (0, 0.75), (-0.5, 0.3), (-0.9, 0.3), closed=True)
        arc(0.15, 0, 0.35, 0.4, -50, 50)
        arc(0.15, 0, 0.7, 0.75, -50, 50)
    elif name == "privacy":
        lines((-0.7, -0.1), (0.7, -0.1), (0.7, 0.9), (-0.7, 0.9), closed=True)
        arc(0, -0.1, 0.45, 0.6, 180, 360)
        circle(0, 0.4, 0.12)
    elif name == "sign_out":
        lines((0.1, -0.85), (-0.8, -0.85), (-0.8, 0.85), (0.1, 0.85))
        lines((-0.3, 0), (0.9, 0))
        lines((0.55, -0.35), (0.9, 0), (0.55, 0.35))
    elif name == "back":
        lines((0.9, 0), (-0.8, 0))
        lines((-0.35, -0.5), (-0.85, 0), (-0.35, 0.5))
    else:
        circle(0, 0, 0.3)
