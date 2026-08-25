"For testing only, delete this file after testing is complete."

import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

def open_image():
    path = filedialog.askopenfilename()
    if path:
        img = Image.open(path).resize((200, 200))
        img_tk = ImageTk.PhotoImage(img)
        label.config(image=img_tk)
        label.image = img_tk

root = tk.Tk()
root.title("GUI Test")
btn = tk.Button(root, text="Upload Image", command=open_image)
btn.pack()
label = tk.Label(root)
label.pack()
root.mainloop()
