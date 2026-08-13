#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Piper VLM Control Panel - robot arm control GUI

Layout:
  Left:  MuJoCo viewer perspective (matches MuJoCo window view)
  Right: End-effector camera (eye-in-hand)
  Bottom: VLM chat + status bar

Usage:
  source ~/piper_ws/install/setup.bash
  ros2 run piper_vlm_bringup control_panel
"""
import tkinter as tk
from tkinter import scrolledtext
import threading, queue, json, time, os, re, sys, locale
import requests, numpy as np
from PIL import Image as PILImage, ImageTk
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image as ROSImage, JointState
from std_msgs.msg import String
from geometry_msgs.msg import Pose

# ---- Force UTF-8 ----
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ---- Detect available CJK font ----
def _detect_font():
    """Detect available CJK font using Tcl-level call (no tkinter.font needed)."""
    root = tk.Tk()
    root.withdraw()
    try:
        families = [f.lower() for f in root.tk.call("font", "families")]
    except Exception:
        root.destroy()
        print("[ControlPanel] Font query failed, using default")
        return "TkDefaultFont"
    root.destroy()

    cjk_candidates = [
        "noto sans cjk sc", "wenquanyi micro hei", "wenquanyi zen hei",
        "noto sans cjk", "wqy microhei", "dejavu sans",
        "noto sans sc", "noto sans", "sans", "arial unicode ms",
        "microsoft yahei", "simhei", "simsun",
    ]
    for name in cjk_candidates:
        for f in families:
            if name in f:
                print(f"[ControlPanel] Using CJK font: {f}")
                return f

    print("[ControlPanel] No CJK font found, attempting to install...")
    import subprocess
    try:
        subprocess.run(
            ["sudo", "apt-get", "install", "-y", "fonts-noto-cjk"],
            capture_output=True, timeout=60
        )
        subprocess.run(["fc-cache", "-fv"], capture_output=True, timeout=10)
        print("[ControlPanel] CJK font installed. Please restart the panel.")
    except Exception as e:
        print(f"[ControlPanel] Font install failed: {e}")
    return "TkDefaultFont"

FONT_CJK = _detect_font()
FONT_MONO = "Consolas"
print(f"[ControlPanel] Using CJK font: {FONT_CJK}")

# ---- Colors ----
C = {
    "bg": "#1e1e2e", "frame": "#252536", "text": "#cdd6f4",
    "sub": "#a6adc8", "accent": "#89b4fa", "green": "#a6e3a1",
    "red": "#f38ba8", "yellow": "#f9e2af", "input": "#313244",
    "border": "#45475a",
}

# ---- VLM System Prompt ----
SYSTEM_PROMPT = """You are a robot arm control assistant. You control a Piper 6-DOF robotic arm with a gripper in MuJoCo simulation.

## Scene
- Arm on table (height 0.752m)
- Objects: blue bottle, white cup, red apple, red can, blue book

## Commands
- pick <object>: pick up object
- place <location>: place object (e.g. "right side", "left side")
- move_joints <j1 j2 j3 j4 j5 j6>: set joint angles in radians
- home: return to home position
- open_gripper / close_gripper

## Response (exact JSON only, no markdown)
{"message": "your Chinese response", "command": "command or empty"}

## Rules
1. Always respond in Chinese
2. If user wants action, put command in "command" field
3. If just chatting, set "command" to ""
4. Object names: 蓝色瓶子, 白色杯子, 红色苹果, 红色罐子, 蓝色书
5. Be concise and friendly"""


# ============================================================================
class ImageSub(Node):
    def __init__(self, iq, sq):
        super().__init__("ctrl_panel_sub")
        self.iq, self.sq = iq, sq
        self.create_subscription(ROSImage, "camera/image_raw", self._ee_cb, 10)
        self.create_subscription(ROSImage, "camera/viewer/image_raw", self._vw_cb, 10)
        self.create_subscription(JointState, "joint_states_single", self._jt_cb, 10)
        self.create_subscription(Pose, "end_pose", self._ps_cb, 10)

    def _to_np(self, m):
        return np.frombuffer(m.data, np.uint8).reshape((m.height, m.width, 3))

    def _ee_cb(self, m):
        try: self.iq.put(("ee", self._to_np(m)))
        except: pass

    def _vw_cb(self, m):
        try: self.iq.put(("viewer", self._to_np(m)))
        except: pass

    def _jt_cb(self, m):
        try: self.sq.put(("j", {"n": list(m.name), "p": list(m.position)}))
        except: pass

    def _ps_cb(self, m):
        try: self.sq.put(("e", {"x": round(m.position.x,3), "y": round(m.position.y,3), "z": round(m.position.z,3)}))
        except: pass


# ============================================================================
class VLM:
    def __init__(self):
        self.key = os.environ.get("DASHSCOPE_API_KEY", "")
        self.url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        self.model = "qwen-vl-max"

    def ask(self, text, hist=None):
        if not self.key:
            return {"message": "VLM API key not set.", "command": ""}
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        if hist: msgs.extend(hist)
        msgs.append({"role": "user", "content": text})
        try:
            r = requests.post(self.url, json={
                "model": self.model, "messages": msgs,
                "temperature": 0.3, "max_tokens": 1024,
            }, headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
            }, timeout=30)
            r.encoding = "utf-8"
            if r.status_code != 200:
                return {"message": f"API error HTTP {r.status_code}", "command": ""}
            try:
                data = r.json()
            except Exception:
                raw_bytes = r.content
                try:
                    data = json.loads(raw_bytes.decode('utf-8'))
                except Exception:
                    return {"message": "VLM response decode failed", "command": ""}
            raw = data["choices"][0]["message"]["content"]
            if isinstance(raw, bytes):
                raw = raw.decode('utf-8', errors='replace')
            return self._parse(raw)
        except requests.exceptions.Timeout:
            return {"message": "API timeout, retry.", "command": ""}
        except Exception as e:
            return {"message": f"API error: {e}", "command": ""}

    def _parse(self, raw):
        """Parse VLM response, handling various formats and encoding issues."""
        raw = raw.strip()
        raw = raw.replace('\ufeff', '').replace('\u200b', '')

        m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw, re.DOTALL)
        if m:
            try:
                result = json.loads(m.group(1))
                return self._normalize(result)
            except json.JSONDecodeError:
                pass

        try:
            result = json.loads(raw)
            return self._normalize(result)
        except json.JSONDecodeError:
            pass

        m2 = re.search(r'\{[^{}]*"message"\s*:\s*"[^"]*"[^{}]*\}', raw, re.DOTALL)
        if m2:
            try:
                result = json.loads(m2.group(0))
                return self._normalize(result)
            except json.JSONDecodeError:
                pass

        has_chinese = False
        for ch in raw[:50]:
            cp = ord(ch)
            if (0x4E00 <= cp <= 0x9FFF) or (0x3000 <= cp <= 0x303F) or (0xFF00 <= cp <= 0xFFEF):
                has_chinese = True
                break
            if ch.isascii() and ch.isalpha():
                has_chinese = True
                break
        if len(raw) > 100 and not has_chinese:
            return {"message": "VLM returned unrecognizable content. Please try again.", "command": ""}

        return {"message": raw, "command": ""}

    def _normalize(self, result):
        if not isinstance(result, dict):
            return {"message": str(result), "command": ""}
        msg = result.get("message", "")
        cmd = result.get("command", "")
        if msg is None:
            msg = ""
        if cmd is None:
            cmd = ""
        return {"message": str(msg), "command": str(cmd)}


# ============================================================================
class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Piper VLM Control Panel")
        self.root.configure(bg=C["bg"])
        self.root.geometry("1320x900")
        self.root.minsize(1000, 700)

        self.iq = queue.Queue(maxsize=10)
        self.sq = queue.Queue(maxsize=10)
        self.jt = {"n": [], "p": []}
        self.ep = {"x": 0, "y": 0, "z": 0}
        self.vlm = VLM()
        self.hist = []
        self.pub = None
        self.joint_pub = None

        self._ui()
        self._start_ros()
        self._update()
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _ui(self):
        m = tk.Frame(self.root, bg=C["bg"])
        m.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # ---- Top: Dual Views ----
        cf = tk.Frame(m, bg=C["bg"])
        cf.pack(fill=tk.BOTH, expand=True, pady=(0, 4))

        # LEFT: MuJoCo viewer perspective
        left = tk.LabelFrame(cf, text=" Global View (MuJoCo Perspective) ",
                             bg=C["frame"], fg=C["accent"],
                             font=(FONT_CJK, 10, "bold"), relief=tk.GROOVE, bd=1)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))
        self.lbl_vw = tk.Label(left, bg=C["bg"], text="Waiting for viewer camera...",
                                fg=C["sub"], font=(FONT_CJK, 10))
        self.lbl_vw.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # RIGHT: End-effector camera
        right = tk.LabelFrame(cf, text=" End-Effector View (Eye-in-Hand) ",
                              bg=C["frame"], fg=C["accent"],
                              font=(FONT_CJK, 10, "bold"), relief=tk.GROOVE, bd=1)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(4, 0))
        self.lbl_ee = tk.Label(right, bg=C["bg"], text="Waiting for ee_camera...",
                                fg=C["sub"], font=(FONT_CJK, 10))
        self.lbl_ee.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # ---- Status ----
        sf = tk.Frame(m, bg=C["frame"], height=28)
        sf.pack(fill=tk.X, pady=(0, 4))
        sf.pack_propagate(False)
        self.st = tk.Label(sf, text="Initializing...", bg=C["frame"], fg=C["sub"],
                            font=(FONT_CJK, 9), anchor=tk.W)
        self.st.pack(fill=tk.X, padx=8, pady=2)

        # ---- Chat ----
        ch = tk.Frame(m, bg=C["bg"], height=280)
        ch.pack(fill=tk.BOTH, expand=False, pady=(4, 0))

        hd = tk.Frame(ch, bg=C["frame"])
        hd.pack(fill=tk.X, pady=(0, 2))
        tk.Label(hd, text=" VLM Chat ", bg=C["frame"], fg=C["accent"],
                 font=(FONT_CJK, 10, "bold")).pack(side=tk.LEFT, padx=4)
        tk.Button(hd, text="Clear", command=self._clear,
                  bg=C["input"], fg=C["text"], font=(FONT_CJK, 9),
                  relief=tk.FLAT, padx=8).pack(side=tk.RIGHT, padx=4, pady=2)

        self.chat = scrolledtext.ScrolledText(ch, wrap=tk.WORD, state=tk.DISABLED,
                                               bg=C["input"], fg=C["text"],
                                               font=(FONT_CJK, 10), relief=tk.FLAT)
        self.chat.pack(fill=tk.BOTH, expand=True, pady=(0, 4))
        for t, c in [("user", "#89b4fa"), ("vlm", "#a6e3a1"), ("sys", "#f9e2af"), ("err", "#f38ba8"), ("ts", "#6c7086")]:
            self.chat.tag_configure(t, foreground=c, font=(FONT_CJK, 10, "bold") if t == "user" else (FONT_CJK, 10))
        self.chat.tag_configure("ts", foreground="#6c7086", font=(FONT_MONO, 8))

        # Input (Text widget for IME support)
        inf = tk.Frame(ch, bg=C["bg"])
        inf.pack(fill=tk.X, pady=(0, 2))

        self.inp = tk.Text(inf, height=2, bg=C["input"], fg=C["text"],
                           font=(FONT_CJK, 10), relief=tk.FLAT, wrap=tk.WORD,
                           insertbackground=C["accent"], padx=6, pady=4)
        self.inp.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.inp.bind("<Control-Return>", lambda e: self._send())
        self.inp.bind("<Shift-Return>", lambda e: None)
        self.inp.focus_set()

        self.paste_btn = tk.Button(inf, text="Paste", command=self._paste_clip,
                                    bg=C["input"], fg=C["text"], font=(FONT_CJK, 9),
                                    relief=tk.FLAT, padx=8)
        self.paste_btn.pack(side=tk.RIGHT, padx=(0, 4))
        self.btn = tk.Button(inf, text="Send (Ctrl+Enter)", command=self._send,
                             bg=C["accent"], fg=C["bg"], font=(FONT_CJK, 10, "bold"),
                             relief=tk.FLAT, padx=12)
        self.btn.pack(side=tk.RIGHT)

        self._add("vlm", "Hello! I am your Piper robot arm control assistant.\n\n"
                  "You can:\n"
                  "  - Pick up: '把蓝色瓶子拿起来'\n"
                  "  - Move: '把机械臂回到初始位置'\n"
                  "  - Ask: '桌上有哪些物体？'\n\n"
                  "Type a command (Ctrl+Enter to send)!")

    def _add(self, who, msg):
        self.chat.configure(state=tk.NORMAL)
        ts = time.strftime("%H:%M:%S")
        self.chat.insert(tk.END, f"[{ts}] ", "ts")
        label = {"user": "You", "vlm": "VLM", "sys": "Sys", "err": "Err"}.get(who, who)
        self.chat.insert(tk.END, f"{label}: ", who)
        self.chat.insert(tk.END, f"{msg}\n\n", who)
        self.chat.configure(state=tk.DISABLED)
        self.chat.see(tk.END)

    def _clear(self):
        self.chat.configure(state=tk.NORMAL)
        self.chat.delete(1.0, tk.END)
        self.chat.configure(state=tk.DISABLED)

    def _paste_clip(self):
        """Paste from clipboard - workaround for WSLg IME limitation"""
        try:
            clip = self.root.clipboard_get()
            self.inp.insert(tk.END, clip)
            self.inp.focus_set()
        except tk.TclError:
            self._add("err", "Clipboard is empty")

    def _send_gripper(self, value):
        # Send gripper open/close directly to MuJoCo
        try:
            msg = JointState()
            jp = self.jt.get("p", [0,0,0,0,0,0])
            msg.name = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
            msg.position = list(jp[:6]) + [float(value)]
            if hasattr(self, "joint_pub") and self.joint_pub:
                self.joint_pub.publish(msg)
                action = "opened" if value < 0.01 else "closed"
                self._add("sys", f"Gripper {action}")
            else:
                self._add("err", "Joint publisher not ready")
        except Exception as e:
            self._add("err", f"Gripper error: {e}")

    def _send_joint_command(self, cmd_str):
        """Parse move_joints command and send directly to MuJoCo"""
        try:
            parts = cmd_str.split()
            if len(parts) >= 7:
                joints = [float(x) for x in parts[1:7]]
                msg = JointState()
                msg.name = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
                msg.position = joints + [0.0]
                if self.joint_pub:
                    self.joint_pub.publish(msg)
                    self._add("sys", f"Joint command sent: {joints}")
                else:
                    self._add("err", "Joint publisher not ready")
            else:
                self._add("err", f"Invalid joint command: {cmd_str}")
        except Exception as e:
            self._add("err", f"Joint command error: {e}")

    def _send(self):
        text = self.inp.get("1.0", tk.END).strip()
        if not text:
            return
        self.inp.delete("1.0", tk.END)
        self._add("user", text)

        # Direct joint control: move_joints j1 j2 j3 j4 j5 j6
        if text.lower().startswith("move_joints"):
            self._send_joint_command(text)
            return

        self.btn.configure(state=tk.DISABLED, text="Thinking...")
        threading.Thread(target=self._vlm_thread, args=(text,), daemon=True).start()

    def _vlm_thread(self, text):
        try:
            result = self.vlm.ask(text, self.hist)
            self.hist.append({"role": "user", "content": text})
            self.hist.append({"role": "assistant", "content": json.dumps(result, ensure_ascii=False)})
            if len(self.hist) > 20:
                self.hist = self.hist[-20:]
            self.root.after(0, lambda: self._handle(result, text))
        except Exception as e:
            self.root.after(0, self._err, str(e))

    def _handle(self, r, original_text=""):
        self.btn.configure(state=tk.NORMAL, text="Send (Ctrl+Enter)")
        msg = r.get("message", "")
        cmd = r.get("command", "").strip()
        if msg:
            self._add("vlm", msg)
        if not cmd:
            return
        self._add("sys", f"Executing: {cmd}")
        # Direct control commands (bypass vlm_planner)
        if cmd.lower().startswith("move_joints"):
            self._send_joint_command(cmd)
        elif cmd.lower() == "home":
            self._send_joint_command("move_joints 0.0 0.5 -1.0 0.0 0.0 0.0")
        elif cmd.lower() == "open_gripper":
            self._send_gripper(0.0)
        elif cmd.lower() == "close_gripper":
            self._send_gripper(0.06)
        else:
            # Task commands (pick/place) -> send original text to vlm_planner
            if self.pub:
                try:
                    m = String()
                    m.data = original_text if original_text else cmd
                    self.pub.publish(m)
                    self._add("sys", f"Sent to planner: {m.data}")
                except Exception as e:
                    self._add("err", f"Send failed: {e}")
            else:
                self._add("err", "ROS2 publisher not ready.")

    def _err(self, e):
        self.btn.configure(state=tk.NORMAL, text="Send (Ctrl+Enter)")
        self._add("err", f"VLM error: {e}")

    def _start_ros(self):
        threading.Thread(target=self._spin, daemon=True).start()

    def _spin(self):
        try:
            rclpy.init(args=[])
            n = ImageSub(self.iq, self.sq)
            n.pub = n.create_publisher(String, "user_command", 10)
            n.joint_pub = n.create_publisher(JointState, "joint_ctrl_single", 10)
            self.pub = n.pub
            self.joint_pub = n.joint_pub
            self.root.after(0, lambda: self.st.configure(text="ROS2 connected. Ready."))
            rclpy.spin(n)
        except Exception as e:
            self.root.after(0, lambda e=e: self.st.configure(text=f"ROS2 error: {e}"))
        finally:
            try:
                if 'n' in locals(): n.destroy_node()
                if rclpy.ok(): rclpy.shutdown()
            except: pass

    def _update(self):
        try:
            while not self.sq.empty():
                k, v = self.sq.get_nowait()
                if k == "j": self.jt = v
                elif k == "e": self.ep = v
            if self.jt["p"]:
                jp = [f"{p:.2f}" for p in self.jt["p"][:6]]
                g = self.jt["p"][6] if len(self.jt["p"]) > 6 else 0
                p = self.ep
                self.st.configure(text=f"Joints: [{', '.join(jp)}] | Gripper: {g:.2f} | Pose: ({p['x']:.2f}, {p['y']:.2f}, {p['z']:.2f})")

            latest_ee = latest_vw = None
            while not self.iq.empty():
                k, img = self.iq.get_nowait()
                if k == "ee": latest_ee = img
                elif k == "viewer": latest_vw = img

            if latest_vw is not None:
                self._show(latest_vw, self.lbl_vw)
            if latest_ee is not None:
                self._show(latest_ee, self.lbl_ee)
        except: pass
        self.root.after(50, self._update)

    def _show(self, arr, lbl):
        try:
            h, w = arr.shape[:2]
            s = min(620/w, 450/h, 1.0)
            pil = PILImage.fromarray(arr)
            if s < 1.0:
                pil = pil.resize((int(w*s), int(h*s)), PILImage.LANCZOS)
            p = ImageTk.PhotoImage(pil)
            lbl.configure(image=p, text="")
            lbl.image = p
        except: pass

    def _close(self):
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    App().run()


if __name__ == "__main__":
    main()
