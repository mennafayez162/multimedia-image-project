import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

from session4 import crop_image, grayscale_stages, binary_stages, resize_image, rotate_image
from session5 import rgb_histogram_stages
from session6 import to_cmy, to_hsv, cmyk_stages
from session7 import quantize_stages

OPERATIONS = {
    "Color → Grayscale": grayscale_stages,
    "Grayscale → Binary": binary_stages,
    "Resize": resize_image,
    "Rotate": rotate_image,
    "Crop": crop_image,
    "RGB Histogram": rgb_histogram_stages,
    "RGB → CMY": to_cmy,
    "RGB → CMYK": cmyk_stages,
    "BGR → HSV": to_hsv,
    "Quantization": quantize_stages,
}

STAGED = (grayscale_stages, binary_stages, rgb_histogram_stages, cmyk_stages, quantize_stages)

LABS = [
    ("SESSION 4  -  DIGITAL IMAGES", ["Color → Grayscale", "Grayscale → Binary", "Resize",
                                      "Rotate", "Crop"]),
    ("SESSION 5  -  HISTOGRAM", ["RGB Histogram"]),
    ("SESSION 6  -  COLOR MODELS", ["RGB → CMY", "RGB → CMYK", "BGR → HSV"]),
    ("SESSION 7  -  QUANTIZATION", ["Quantization"]),
]

BG = "#0e1117"
HEADER = "#151a24"
CARD = "#1a2030"
HOVER = "#232b3f"
BORDER = "#2a3247"
FIELD = "#10141d"
TEXT = "#e6e9f2"
MUTED = "#8a93aa"
ACCENT = "#5b8cff"
ACCENT_HI = "#7aa2ff"
OK = "#3ecf8e"
ERR = "#ff6b6b"
FONT = "Segoe UI"


class FlatButton(tk.Label):
    def __init__(self, master, text, command, primary=True):
        super().__init__(master, text=text, font=(FONT, 11, "bold"), padx=16, pady=10)
        self.command = command
        self.primary = primary
        self.enabled = True
        self.paint(False)
        self.bind("<Enter>", lambda e: self.paint(True))
        self.bind("<Leave>", lambda e: self.paint(False))
        self.bind("<Button-1>", self.click)

    def paint(self, hover):
        if not self.enabled:
            self.configure(bg=CARD, fg=MUTED, cursor="arrow")
        elif self.primary:
            self.configure(bg=ACCENT_HI if hover else ACCENT, fg="white", cursor="hand2")
        else:
            self.configure(bg=BORDER if hover else HOVER, fg=TEXT, cursor="hand2")

    def click(self, event):
        if self.enabled:
            self.command()

    def set_enabled(self, enabled):
        self.enabled = enabled
        self.paint(False)


class ChoiceList(tk.Frame):
    def __init__(self, master, items, variable, command=None):
        super().__init__(master, bg=CARD)
        self.variable = variable
        self.labels = {}
        for text, value in items:
            label = tk.Label(self, text=text, anchor="w", font=(FONT, 10), padx=10, pady=4,
                             cursor="hand2")
            label.pack(fill="x")
            label.bind("<Button-1>", lambda e, v=value: self.select(v, command))
            label.bind("<Enter>", lambda e, v=value: self.paint(v, True))
            label.bind("<Leave>", lambda e, v=value: self.paint(v, False))
            self.labels[value] = label
        variable.trace_add("write", lambda *args: self.refresh())
        self.refresh()

    def select(self, value, command):
        self.variable.set(value)
        if command:
            command()

    def paint(self, value, hover):
        selected = self.variable.get() == value
        bg = HOVER if (selected or hover) else CARD
        self.labels[value].configure(bg=bg, fg=TEXT if selected else MUTED,
                                     font=(FONT, 10, "bold" if selected else "normal"))

    def refresh(self):
        for value in self.labels:
            self.paint(value, False)


def make_card(parent, title):
    outer = tk.Frame(parent, bg=BORDER, padx=1, pady=1)
    inner = tk.Frame(outer, bg=CARD)
    inner.pack(fill="both", expand=True)
    tk.Label(inner, text=title, font=(FONT, 10, "bold"), fg=TEXT, bg=CARD).pack(
        anchor="w", padx=14, pady=(12, 6))
    body = tk.Frame(inner, bg=CARD)
    body.pack(fill="x", padx=14, pady=(0, 12))
    return outer, body


class ImagePanel(tk.Frame):
    def __init__(self, master, title, empty_text, on_select=None):
        super().__init__(master, bg=BORDER, padx=1, pady=1)
        inner = tk.Frame(self, bg=CARD)
        inner.pack(fill="both", expand=True)

        head = tk.Frame(inner, bg=CARD)
        head.pack(fill="x", padx=14, pady=(12, 8))
        self.title_label = tk.Label(head, text=title, font=(FONT, 10, "bold"), fg=TEXT, bg=CARD)
        self.title_label.pack(side="left")
        self.info_label = tk.Label(head, text="", font=(FONT, 9), fg=MUTED, bg=CARD)
        self.info_label.pack(side="right")

        self.canvas = tk.Canvas(inner, bg=FIELD, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.job = None
        self.canvas.bind("<Configure>", self.on_resize)

        self.on_select = on_select
        if on_select:
            self.canvas.configure(cursor="crosshair")
            self.canvas.bind("<ButtonPress-1>", self.press)
            self.canvas.bind("<B1-Motion>", self.drag)
            self.canvas.bind("<ButtonRelease-1>", self.release)

        self.image = None
        self.photo = None
        self.full_size = None
        self.area = None
        self.selection = None
        self.start = None
        self.empty_text = empty_text

    def show(self, img):
        self.image = None
        self.full_size = None
        self.selection = None
        self.start = None
        if img is not None:
            self.full_size = img.size
            self.image = img.convert("RGB")
            self.image.thumbnail((1800, 1800))
        self.redraw()

    def on_resize(self, event):
        if self.job:
            self.after_cancel(self.job)
        self.job = self.after(40, self.redraw)

    def redraw(self):
        self.canvas.delete("all")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.image is None:
            self.area = None
            self.canvas.create_text(width // 2, height // 2, text=self.empty_text,
                                    fill=MUTED, font=(FONT, 11))
            return
        w, h = self.image.size
        scale = min((width - 8) / w, (height - 8) / h)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        self.photo = ImageTk.PhotoImage(self.image.resize(size, Image.Resampling.BILINEAR))
        self.canvas.create_image(width // 2, height // 2, image=self.photo)
        self.area = (width / 2 - size[0] / 2, height / 2 - size[1] / 2, size[0], size[1])
        self.draw_selection()

    def to_fraction(self, x, y):
        left, top, w, h = self.area
        return min(max((x - left) / w, 0), 1), min(max((y - top) / h, 0), 1)

    def press(self, event):
        if self.area is None:
            return
        self.start = self.to_fraction(event.x, event.y)
        self.selection = None
        self.draw_selection()

    def drag(self, event):
        if self.start is None:
            return
        fx, fy = self.to_fraction(event.x, event.y)
        sx, sy = self.start
        self.selection = (min(sx, fx), min(sy, fy), max(sx, fx), max(sy, fy))
        self.draw_selection()

    def release(self, event):
        if self.start is None:
            return
        self.drag(event)
        self.start = None
        box = self.get_box()
        if box is None:
            self.selection = None
            self.draw_selection()
        self.on_select(box)

    def draw_selection(self):
        self.canvas.delete("selection")
        if self.selection is None or self.area is None:
            return
        left, top, w, h = self.area
        fx1, fy1, fx2, fy2 = self.selection
        self.canvas.create_rectangle(left + fx1 * w, top + fy1 * h, left + fx2 * w, top + fy2 * h,
                                     outline=ACCENT_HI, width=2, dash=(5, 3), tags="selection")

    def get_box(self):
        if self.selection is None or self.full_size is None:
            return None
        W, H = self.full_size
        fx1, fy1, fx2, fy2 = self.selection
        left, top, right, bottom = int(fx1 * W), int(fy1 * H), int(fx2 * W), int(fy2 * H)
        if right - left < 1 or bottom - top < 1:
            return None
        return left, top, right, bottom


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Multimedia Image Lab")
        self.configure(bg=BG)
        width = min(1280, self.winfo_screenwidth() - 100)
        height = min(880, self.winfo_screenheight() - 120)
        self.geometry(f"{width}x{height}")
        self.minsize(900, 560)

        self.original = None
        self.result = None
        self.stages = None
        self.stage_name = None
        self.stage_index = 0

        self.op_var = tk.StringVar(value=list(OPERATIONS)[0])
        self.width_var = tk.StringVar(value="300")
        self.height_var = tk.StringVar(value="300")
        self.angle_var = tk.StringVar(value="90 right")

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.build_header()
        self.build_body()
        self.build_status()
        self.on_operation_change()

    def build_header(self):
        header = tk.Frame(self, bg=HEADER)
        header.grid(row=0, column=0, sticky="ew")
        tk.Label(header, text="◆", font=(FONT, 18), fg=ACCENT, bg=HEADER).pack(
            side="left", padx=(20, 8), pady=12)
        tk.Label(header, text="Multimedia Image Lab", font=(FONT, 15, "bold"),
                 fg=TEXT, bg=HEADER).pack(side="left")

    def build_body(self):
        body = tk.Frame(self, bg=BG)
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self.side = tk.Frame(body, bg=BG, width=310)
        self.side.grid(row=0, column=0, sticky="ns", padx=(16, 8), pady=16)
        self.side.pack_propagate(False)

        bottom = tk.Frame(self.side, bg=BG)
        bottom.pack(side="bottom", fill="x")

        self.options_card, self.options_body = make_card(bottom, "Options")
        self.build_options()

        self.buttons = tk.Frame(bottom, bg=BG)
        self.buttons.pack(fill="x", pady=(10, 0))
        FlatButton(self.buttons, "Convert   ▶", self.convert).pack(fill="x", pady=(0, 8))
        self.save_button = FlatButton(self.buttons, "Save Result", self.save_result, primary=False)
        self.save_button.pack(fill="x")
        self.save_button.set_enabled(False)

        area = tk.Frame(self.side, bg=BG)
        area.pack(side="top", fill="both", expand=True, pady=(0, 10))
        self.scroll_canvas = tk.Canvas(area, bg=BG, width=1, highlightthickness=0,
                                       yscrollincrement=20)
        self.scroll_canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(self.scroll_canvas, bg=BG)
        self.inner_window = self.scroll_canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", self.update_scroll)
        self.scroll_canvas.bind("<Configure>", self.update_scroll)
        self.bind_all("<MouseWheel>", self.on_wheel)

        card, content = make_card(inner, "Image")
        card.pack(fill="x", pady=(0, 10))
        FlatButton(content, "Upload Image", self.upload_image, primary=False).pack(fill="x")
        self.file_label = tk.Label(content, text="No image loaded", font=(FONT, 9), fg=MUTED,
                                   bg=CARD, anchor="w", wraplength=250)
        self.file_label.pack(fill="x", pady=(8, 0))

        self.conversion_card, content = make_card(inner, "Conversion")
        self.conversion_card.pack(fill="x")
        for index, (title, names) in enumerate(LABS):
            tk.Label(content, text=title, font=(FONT, 8, "bold"), fg=ACCENT, bg=CARD,
                     anchor="w").pack(fill="x", pady=(0 if index == 0 else 8, 2))
            items = [(name, name) for name in names]
            ChoiceList(content, items, self.op_var, self.on_operation_change).pack(fill="x")

        main = tk.Frame(body, bg=BG)
        main.grid(row=0, column=1, sticky="nsew", padx=(8, 16), pady=16)
        main.columnconfigure((0, 1), weight=1, uniform="images")
        main.rowconfigure(0, weight=1)

        self.original_panel = ImagePanel(main, "Original", "Upload an image to start",
                                         on_select=self.on_select)
        self.result_panel = ImagePanel(main, "Result", "The result appears here")
        self.original_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.result_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

    def update_scroll(self, event=None):
        canvas = self.scroll_canvas
        canvas.itemconfigure(self.inner_window, width=canvas.winfo_width())
        bbox = canvas.bbox("all")
        canvas.configure(scrollregion=bbox)
        if bbox[3] <= canvas.winfo_height():
            canvas.yview_moveto(0)

    def on_wheel(self, event):
        widget = self.winfo_containing(event.x_root, event.y_root)
        while widget is not None and widget is not self.side:
            widget = widget.master
        canvas = self.scroll_canvas
        if widget is self.side and canvas.bbox("all")[3] > canvas.winfo_height():
            canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def build_options(self):
        self.crop_frame = tk.Frame(self.options_body, bg=CARD)
        tk.Label(self.crop_frame, text="Drag with the mouse on the Original image to select "
                 "the area to crop.", font=(FONT, 9), fg=TEXT, bg=CARD, anchor="w",
                 justify="left", wraplength=250).pack(fill="x")
        self.selection_label = tk.Label(self.crop_frame, text="No area selected",
                                        font=(FONT, 9, "bold"), fg=ACCENT, bg=CARD, anchor="w")
        self.selection_label.pack(fill="x", pady=(6, 0))

        self.size_frame = tk.Frame(self.options_body, bg=CARD)
        for column, (text, variable) in enumerate((("Width", self.width_var),
                                                   ("Height", self.height_var))):
            cell = tk.Frame(self.size_frame, bg=CARD)
            cell.grid(row=0, column=column, sticky="w", padx=(0, 12))
            tk.Label(cell, text=text + " (px)", font=(FONT, 9), fg=MUTED, bg=CARD).pack(anchor="w")
            tk.Entry(cell, textvariable=variable, width=7, justify="center", relief="flat",
                     font=(FONT, 11), bg=FIELD, fg=TEXT, insertbackground=TEXT,
                     highlightthickness=1, highlightbackground=BORDER,
                     highlightcolor=ACCENT).pack(anchor="w", ipady=4)

        self.angle_frame = tk.Frame(self.options_body, bg=CARD)
        tk.Label(self.angle_frame, text="Angle", font=(FONT, 9), fg=MUTED,
                 bg=CARD).pack(anchor="w", pady=(0, 4))
        angles = [("90° right (clockwise)", "90 right"),
                  ("90° left (counter-clockwise)", "90 left"), ("180°", "180")]
        ChoiceList(self.angle_frame, angles, self.angle_var).pack(fill="x")

        self.stage_frame = tk.Frame(self.options_body, bg=CARD)
        self.stage_title = tk.Label(self.stage_frame, text="Stages", font=(FONT, 10, "bold"),
                                    fg=ACCENT, bg=CARD, anchor="w")
        self.stage_title.pack(fill="x")
        self.stage_text = tk.Label(self.stage_frame, text="", font=(FONT, 9), fg=TEXT, bg=CARD,
                                   anchor="w", justify="left", wraplength=250)
        self.stage_text.pack(fill="x", pady=(2, 8))
        row = tk.Frame(self.stage_frame, bg=CARD)
        row.pack(fill="x")
        row.columnconfigure((0, 1), weight=1, uniform="stage")
        self.prev_button = FlatButton(row, "◀  Previous", lambda: self.change_stage(-1),
                                      primary=False)
        self.next_button = FlatButton(row, "Next  ▶", lambda: self.change_stage(1))
        self.prev_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.next_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))

    def build_status(self):
        bar = tk.Frame(self, bg=HEADER)
        bar.grid(row=2, column=0, sticky="ew")
        self.dot = tk.Label(bar, text="●", font=(FONT, 9), fg=OK, bg=HEADER)
        self.dot.pack(side="left", padx=(16, 6), pady=6)
        self.status = tk.Label(bar, text="Ready", font=(FONT, 9), fg=TEXT, bg=HEADER, anchor="w")
        self.status.pack(side="left", fill="x", expand=True)

    def set_status(self, text, error=False):
        self.dot.configure(fg=ERR if error else OK)
        self.status.configure(text=text)

    def on_operation_change(self):
        for old_frame in (self.crop_frame, self.size_frame, self.angle_frame, self.stage_frame):
            old_frame.pack_forget()
        func = OPERATIONS[self.op_var.get()]
        if func is crop_image:
            frame = self.crop_frame
        elif func is resize_image:
            frame = self.size_frame
        elif func is rotate_image:
            frame = self.angle_frame
        elif func in STAGED:
            frame = self.stage_frame
        else:
            frame = None
        if frame is None:
            self.options_card.pack_forget()
        else:
            self.options_card.pack(fill="x", before=self.buttons)
            frame.pack(fill="x")
        self.refresh_stage_controls()

    def on_select(self, box):
        if box is None:
            self.selection_label.configure(text="No area selected")
            return
        left, top, right, bottom = box
        self.selection_label.configure(
            text=f"Selected: {right - left} × {bottom - top} px  (x={left}, y={top})")

    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff *.webp")])
        if not path:
            return
        try:
            bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            else:
                img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as error:
            messagebox.showerror("Cannot open image", str(error))
            return
        self.original = img
        self.result = None
        self.stages = None
        self.original_panel.show(img)
        self.original_panel.info_label.configure(text=f"{img.width} × {img.height} px")
        self.on_select(None)
        self.result_panel.show(None)
        self.result_panel.title_label.configure(text="Result")
        self.result_panel.info_label.configure(text="")
        self.save_button.set_enabled(False)
        self.refresh_stage_controls()
        self.file_label.configure(text=path.replace("\\", "/").split("/")[-1], fg=TEXT)
        self.set_status("Image loaded")

    def get_options(self, func):
        if func is crop_image:
            box = self.original_panel.get_box()
            if box is None:
                raise ValueError("Drag on the Original image to select the area to crop")
            return {"box": box}
        if func is resize_image:
            try:
                width, height = int(self.width_var.get()), int(self.height_var.get())
            except ValueError:
                raise ValueError("Width and Height must be whole numbers")
            if width < 1 or height < 1:
                raise ValueError("Width and Height must be greater than 0")
            return {"width": width, "height": height}
        if func is rotate_image:
            return {"angle": self.angle_var.get()}
        return {}

    def convert(self):
        if self.original is None:
            self.set_status("Upload an image first", error=True)
            return
        name = self.op_var.get()
        func = OPERATIONS[name]
        try:
            options = self.get_options(func)
            self.config(cursor="watch")
            self.update_idletasks()
            result = func(self.original, **options)
        except Exception as error:
            self.set_status(str(error), error=True)
            return
        finally:
            self.config(cursor="")

        self.result_panel.title_label.configure(text=f"Result: {name}")
        if isinstance(result, list):
            self.stages = result
            self.stage_name = name
            self.stage_index = 0
            self.show_stage()
        else:
            self.stages = None
            self.result = result
            self.result_panel.show(result)
            self.result_panel.info_label.configure(text=f"{result.width} × {result.height} px")
            self.refresh_stage_controls()
        self.save_button.set_enabled(True)
        self.set_status(f"Done: {name}")

    def show_stage(self):
        image = self.stages[self.stage_index][1]
        self.result = image
        self.result_panel.show(image)
        self.result_panel.info_label.configure(
            text=f"Stage {self.stage_index + 1} / {len(self.stages)}")
        self.refresh_stage_controls()

    def refresh_stage_controls(self):
        ready = self.stages is not None and self.stage_name == self.op_var.get()
        if not ready:
            self.stage_title.configure(text="Stages")
            self.stage_text.configure(text="Press Convert, then use Next to go through the stages.")
            self.prev_button.set_enabled(False)
            self.next_button.set_enabled(False)
            return
        self.stage_title.configure(text=f"Stage {self.stage_index + 1} of {len(self.stages)}")
        self.stage_text.configure(text=self.stages[self.stage_index][0])
        self.prev_button.set_enabled(self.stage_index > 0)
        self.next_button.set_enabled(self.stage_index < len(self.stages) - 1)

    def change_stage(self, step):
        if self.stages is None or self.stage_name != self.op_var.get():
            return
        self.stage_index = min(max(self.stage_index + step, 0), len(self.stages) - 1)
        self.show_stage()

    def save_result(self):
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(
            title="Save result", defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("BMP", "*.bmp")])
        if not path:
            return
        try:
            self.result.convert("RGB").save(path)
        except Exception as error:
            messagebox.showerror("Save failed", str(error))
            return
        self.set_status(f"Saved: {path}")


if __name__ == "__main__":
    App().mainloop()
