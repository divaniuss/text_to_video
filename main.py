import os
os.environ['HF_HOME'] = 'I:/AI_Cache/huggingface'
os.environ['TORCH_HOME'] = 'I:/AI_Cache/torch'

import threading
import tkinter as tk
from tkinter import messagebox
import torch
from diffusers import DiffusionPipeline, export_to_video

class TextToVideoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("text to video")
        self.root.geometry("500x350")
        self.pipeline = None

        self.label = tk.Label(root, text="enter text", font=("Arial", 12))
        self.label.pack(pady=10)

        self.text_area = tk.Text(root, height=5, width=50, font=("Arial", 10))
        self.text_area.pack(pady=5)
        self.text_area.insert("1.0", "astronaut riding a horse in space")

        self.generate_btn = tk.Button(root, text="generate", command=self.start_generation_thread,
                                      bg="#050505", fg="white", font=("Arial", 11, "bold"), height=2)
        self.generate_btn.pack(pady=20, fill='x', padx=50)

        self.status_label = tk.Label(root, text="ready", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

    def log(self, message):
        self.status_label.config(text=message)
        self.root.update_idletasks()

    def load_model(self):
        if self.pipeline is None:
            self.log("loading model")
            self.pipeline = DiffusionPipeline.from_pretrained(
                "damo-vilab/text-to-video-ms-1.7b",
                torch_dtype=torch.float16,
                variant="fp16"
            )
            self.pipeline.enable_model_cpu_offload()
            self.pipeline.enable_vae_slicing()
        return self.pipeline

    def start_generation_thread(self):
        text = self.text_area.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("warning", "no text")
            return

        self.generate_btn.config(state=tk.DISABLED, text="generating")
        thread = threading.Thread(target=self.generate_video, args=(text,))
        thread.start()

    def generate_video(self, text):
        try:
            pipe = self.load_model()
            self.log("generating")

            video_frames = pipe(text, num_frames=16).frames[0]
            output_filename = "video_out.mp4"
            export_to_video(video_frames, output_filename, fps=8)

            self.log("done")
            messagebox.showinfo("success", f"saved {output_filename}")

        except Exception as e:
            self.log("error")
            print(e)
            messagebox.showerror("error", str(e))

        finally:
            self.root.after(0, lambda: self.generate_btn.config(state=tk.NORMAL, text="generate"))

root = tk.Tk()
app = TextToVideoApp(root)
root.mainloop()
