# yolo_gui.py
import tkinter as tk
from tkinter import filedialog
from ultralytics import YOLO
from PIL import Image, ImageTk
import os

model = YOLO(r"weights\yolo12x_cs2.pt")  # путь к модели

def select_image():
    file_path = filedialog.askopenfilename(
        title="Выберите изображение",
        filetypes=[("Изображения", "*.png;*.jpg;*.jpeg")]
    )
    if file_path:
        process_image(file_path)

def process_image(img_path):
    results = model.predict(source=img_path, save=True, conf=0.25, device=0)
    saved_img_path = os.path.join(results[0].save_dir, os.path.basename(img_path))
    img = Image.open(saved_img_path)
    img.thumbnail((600, 600))
    img_tk = ImageTk.PhotoImage(img)
    panel.config(image=img_tk)
    panel.image = img_tk

root = tk.Tk()
root.title("YOLO CS2 Object Detection")

btn = tk.Button(root, text="Выбрать изображение", command=select_image)
btn.pack(pady=10)

panel = tk.Label(root)
panel.pack()

root.mainloop()
