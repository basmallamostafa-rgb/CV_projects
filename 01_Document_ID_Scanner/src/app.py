from pathlib import Path
import tkinter as tk
from tkinter import filedialog,messagebox
import cv2
from PIL import Image
from scanner import scan_document,save_results

class App:
    def __init__(self,root):
        self.root=root; root.title("Document & ID Scanner"); root.geometry("520x300")
        self.path=None; self.results=None
        tk.Label(root,text="Automatic Document & ID Scanner",font=("Arial",16,"bold")).pack(pady=18)
        tk.Button(root,text="1. Choose image",width=28,command=self.choose).pack(pady=7)
        self.label=tk.Label(root,text="No image selected"); self.label.pack()
        tk.Button(root,text="2. Scan document",width=28,command=self.scan).pack(pady=7)
        tk.Button(root,text="3. Export scanned page as PDF",width=28,command=self.pdf).pack(pady=7)
        self.status=tk.Label(root,text="Ready",fg="navy"); self.status.pack(pady=12)
    def choose(self):
        p=filedialog.askopenfilename(filetypes=[("Images","*.jpg *.jpeg *.png *.bmp")])
        if p: self.path=Path(p); self.label.config(text=self.path.name)
    def scan(self):
        if not self.path:
            messagebox.showwarning("Choose image","Choose a photo first."); return
        image=cv2.imread(str(self.path))
        try:
            if image is None: raise ValueError("Cannot read selected image.")
            self.results=scan_document(image); save_results(self.results,"results")
            self.status.config(text="Scan complete — see results folder",fg="green")
            messagebox.showinfo("Done","Scan saved in the results folder.")
        except Exception as e: messagebox.showerror("Scan failed",str(e))
    def pdf(self):
        if not self.results:
            messagebox.showwarning("No scan","Run a scan first."); return
        p=filedialog.asksaveasfilename(defaultextension=".pdf",filetypes=[("PDF","*.pdf")],initialfile="scanned_document.pdf")
        if p:
            Image.fromarray(cv2.cvtColor(self.results["scanned"],cv2.COLOR_GRAY2RGB)).save(p,"PDF",resolution=150)
            messagebox.showinfo("Saved",f"PDF saved to {p}")

if __name__=="__main__":
    root=tk.Tk(); App(root); root.mainloop()
