# gs_main.py
import asyncio
import struct
import threading
import time
import socket
import queue
import tkinter as tk

try:
    import customtkinter
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import numpy as np
    from collections import deque
except ImportError:
    print("Dependencies missing.")
    print("Please install using: pip install customtkinter matplotlib numpy")
    exit()

class VirtualJoystick(customtkinter.CTkFrame):
    def __init__(self, master, bg_color="gray20", fg_color="gray70", size=150, spring_x=True, spring_y=True, command=None, x_range=(-1.0, 1.0), y_range=(-1.0,1.0), initial_x=0.0, initial_y=0.0, label=""):
        super().__init__(master, width=size, height=size+20)
        self.size = size
        self.spring_x = spring_x
        self.spring_y = spring_y
        self.command = command
        self.x_range = x_range
        self.y_range = y_range
        self.pack_propagate(False)
        if label:
            customtkinter.CTkLabel(self, text=label).pack(pady=(0,2))
        self.canvas = tk.Canvas(self, width=size, height=size, bg=bg_color, highlightthickness=0)
        self.canvas.pack()
        self.cx, self.cy = size/2, size/2
        self.radius = 15
        self.hx = self._val_to_coord(initial_x, x_range)
        self.hy = self._val_to_coord(initial_y, [y_range[1], y_range[0]])
        self.canvas.create_oval(5, 5, size-5, size-5, outline="gray40", width=2)
        self.canvas.create_line(self.cx, 5, self.cx, size-5, fill="gray40", dash=(2, 2))
        self.canvas.create_line(5, self.cy, size-5, self.cy, fill="gray40", dash=(2, 2))
        self.handle = self.canvas.create_oval(self.hx-self.radius, self.hy-self.radius, self.hx+self.radius, self.hy+self.radius, fill=fg_color, outline="white")
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonPress-1>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        
    def _val_to_coord(self, val, rng): return 10 + (self.size - 20) * ((val - rng[0]) / (rng[1] - rng[0]))
    def _coord_to_val(self, coord, rng):
        norm = max(0.0, min(1.0, (coord - 10) / (self.size - 20)))
        return rng[0] + norm * (rng[1] - rng[0])
        
    def _on_drag(self, event):
        x, y = max(10, min(self.size-10, event.x)), max(10, min(self.size-10, event.y))
        self.canvas.coords(self.handle, x-self.radius, y-self.radius, x+self.radius, y+self.radius)
        self.hx, self.hy = x, y
        self._notify()
        
    def _on_release(self, event):
        nx, ny = self.cx if self.spring_x else self.hx, self.cy if self.spring_y else self.hy
        self.canvas.coords(self.handle, nx-self.radius, ny-self.radius, nx+self.radius, ny+self.radius)
        self.hx, self.hy = nx, ny
        self._notify()
        
    def _notify(self):
        if self.command: self.command(self._coord_to_val(self.hx, self.x_range), self._coord_to_val(self.hy, [self.y_range[1], self.y_range[0]]))

# --- Configuration ---
UART_SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
UART_RX_CHAR_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
UART_TX_CHAR_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

class App(customtkinter.CTk):
    def __init__(self):
        super().__init__()

        self.title("UAV Ground Station (UDP/WiFi)")
        self.geometry("800x700")
        
        self.is_armed = False
        self.control_data = {'r': 0.0, 'p': 0.0, 'y': 0.0, 't': 0.0}
        self.trims = {'r_trim': 0.0, 'p_trim': 0.0, 'y_trim': 0.0}
        self.stop_event = threading.Event()
        self.data_lock = threading.RLock() 
        self.drone_ip = None
        self.sock = None
        self.is_running = True
        
        # Telemetry Data Buffers (for graphing)
        self.MAX_SAMPLES = 100
        self.time_data = deque(maxlen=self.MAX_SAMPLES)
        self.pid_history = {
            'roll': deque(maxlen=self.MAX_SAMPLES),
            'pitch': deque(maxlen=self.MAX_SAMPLES),
            'yaw': deque(maxlen=self.MAX_SAMPLES)
        }
        
        # High-Speed Data Buffers for FFT (Vibration Analysis)
        self.FFT_SAMPLES = 256 # Power of 2 for faster FFT
        self.gyro_x_hist = deque(maxlen=self.FFT_SAMPLES)
        self.gyro_y_hist = deque(maxlen=self.FFT_SAMPLES)
        self.gyro_z_hist = deque(maxlen=self.FFT_SAMPLES)
        self.start_time = time.time()
        
        # Auto-Tune State
        self.auto_tune_enabled = False

        self.grid_columnconfigure((0, 1, 2), weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.left_frame = customtkinter.CTkFrame(self)
        self.left_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        self.mid_frame = customtkinter.CTkFrame(self)
        self.mid_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        self.right_frame = customtkinter.CTkFrame(self)
        self.right_frame.grid(row=0, column=2, padx=10, pady=10, sticky="nsew")

        self.gui_queue = queue.Queue()
        self.after(100, self._process_gui_queue)

        self._create_control_frame()
        self._create_telemetry_frame()
        self._create_pid_frame()
        self._create_motor_test_frame()
        self._create_motor_layout_frame()
        self._create_graphs()

        self.loop = asyncio.new_event_loop()
        self.udp_thread = threading.Thread(target=self._run_udp_loop, daemon=True)
        self.udp_thread.start()
        
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

    def _process_gui_queue(self):
        try:
            while True:
                func, args = self.gui_queue.get_nowait()
                func(*args)
        except queue.Empty:
            pass
        if self.is_running:
            self.after(20, self._process_gui_queue)

    def _create_control_frame(self):
        frame = customtkinter.CTkFrame(self.left_frame)
        frame.pack(pady=10, padx=10, fill="x")
        frame.grid_columnconfigure(1, weight=1)
        customtkinter.CTkLabel(frame, text="Controls").grid(row=0, column=0, columnspan=2, pady=5)
        self.arm_button = customtkinter.CTkButton(frame, text="ARM", command=self._toggle_arm, fg_color="red")
        self.arm_button.grid(row=1, column=0, pady=10, padx=5)
        self.calib_button = customtkinter.CTkButton(frame, text="Calibrate Gyro", command=self._send_gyro_calibration_command, fg_color="orange")
        self.calib_button.grid(row=1, column=1, pady=10, padx=5)
        self.mag_calib_button = customtkinter.CTkButton(frame, text="Calibrate Mag", command=self._send_mag_calibration_command, fg_color="#d68a1a")
        self.mag_calib_button.grid(row=1, column=2, pady=10, padx=5)
        
        self.joystick_frame = customtkinter.CTkFrame(frame)
        self.joystick_frame.grid(row=2, column=0, columnspan=2, pady=10)
        
        self.left_joy = VirtualJoystick(self.joystick_frame, spring_x=True, spring_y=False, 
                                        x_range=(-1.0, 1.0), y_range=(0.0, 1.0), size=120, label="Yaw / Throttle",
                                        command=lambda x, y: self._update_joy_left(x, y))
        self.left_joy.grid(row=0, column=0, padx=5)
        
        self.right_joy = VirtualJoystick(self.joystick_frame, spring_x=True, spring_y=True,
                                         x_range=(-1.0, 1.0), y_range=(-1.0, 1.0), size=120, label="Roll / Pitch",
                                         command=lambda x, y: self._update_joy_right(x, y))
        self.right_joy.grid(row=0, column=1, padx=5)
        
        self.trim_frame = customtkinter.CTkFrame(frame)
        self.trim_frame.grid(row=3, column=0, columnspan=2, pady=5)
        self.roll_trim = self._create_slider(self.trim_frame, "Roll Trim", 0, lambda val: self._update_trim('r_trim', val), from_=-0.2, to=0.2)
        self.pitch_trim = self._create_slider(self.trim_frame, "Pitch Trim", 1, lambda val: self._update_trim('p_trim', val), from_=-0.2, to=0.2)
        self.yaw_trim = self._create_slider(self.trim_frame, "Yaw Trim", 2, lambda val: self._update_trim('y_trim', val), from_=-0.2, to=0.2)

    def _update_joy_left(self, x, y):
        with self.data_lock:
            self.control_data['y'] = float(x)
            self.control_data['t'] = float(y)

    def _update_joy_right(self, x, y):
        with self.data_lock:
            self.control_data['r'] = float(x)
            self.control_data['p'] = float(y)

    def _update_trim(self, key, value):
        with self.data_lock: self.trims[key] = float(value)
        
    def _create_slider(self, parent, text, row, command, from_=-1.0, to=1.0):
        customtkinter.CTkLabel(parent, text=text).grid(row=row, column=0, padx=10)
        slider = customtkinter.CTkSlider(parent, from_=from_, to=to, command=command)
        slider.set(0)
        slider.grid(row=row, column=1, padx=10, pady=5, sticky="ew")
        return slider

    def _create_telemetry_frame(self):
        frame = customtkinter.CTkFrame(self.left_frame)
        frame.pack(pady=10, padx=10, fill="x")
        customtkinter.CTkLabel(frame, text="Telemetry (WiFi STATUS: Disconnected)").pack()
        self.telemetry_label = customtkinter.CTkLabel(frame, text="Wait for connection...", justify="left")
        self.telemetry_label.pack(pady=5)

    def _create_pid_frame(self):
        frame = customtkinter.CTkFrame(self.mid_frame)
        frame.pack(pady=10, padx=10, fill="x")
        customtkinter.CTkLabel(frame, text="PID & Filter Tuning").grid(row=0, column=0, columnspan=4)
        
        self.pid_entries = {}
        defaults = {
            "Roll": {"P": 15.0, "I": 20.0, "D": 5.0},
            "Pitch": {"P": 15.0, "I": 20.0, "D": 5.0},
            "Yaw": {"P": 30.0, "I": 40.0, "D": 0.0}
        }
        for i, axis in enumerate(["Roll", "Pitch", "Yaw"]):
            customtkinter.CTkLabel(frame, text=axis).grid(row=i+1, column=0)
            self.pid_entries[axis] = {
                'P': self._create_pid_entry(frame, i+1, 1, str(defaults[axis]["P"])),
                'I': self._create_pid_entry(frame, i+1, 2, str(defaults[axis]["I"])),
                'D': self._create_pid_entry(frame, i+1, 3, str(defaults[axis]["D"])),
            }
        send_button = customtkinter.CTkButton(frame, text="Send PIDs", command=self._send_pid_tunings)
        send_button.grid(row=4, column=0, columnspan=4, pady=5)
        
        # Auto-Tune Toggle
        self.auto_tune_switch = customtkinter.CTkSwitch(frame, text="Auto-Tune PIDs", command=self._toggle_auto_tune)
        self.auto_tune_switch.grid(row=5, column=0, columnspan=4, pady=5)
        
        # DLPF Slider
        customtkinter.CTkLabel(frame, text="DLPF Alpha (0.1=Low, 1.0=Off)").grid(row=6, column=0, columnspan=4, pady=(10,0))
        self.dlpf_slider = customtkinter.CTkSlider(frame, from_=0.01, to=1.0, command=self._send_dlpf)
        self.dlpf_slider.set(0.386) # Default 100Hz
        self.dlpf_slider.grid(row=7, column=0, columnspan=4, pady=5, sticky="ew")

    def _create_pid_entry(self, parent, row, col, default_val="0.0"):
        entry = customtkinter.CTkEntry(parent, width=60)
        entry.grid(row=row, column=col, padx=5, pady=5)
        entry.insert(0, default_val)
        return entry

    def _create_motor_test_frame(self):
        frame = customtkinter.CTkFrame(self.mid_frame)
        frame.pack(pady=10, padx=10, fill="x")
        customtkinter.CTkLabel(frame, text="Motor Test").grid(row=0, column=0, columnspan=3)
        customtkinter.CTkLabel(frame, text="Motor (0-3):").grid(row=1, column=0)
        self.motor_idx_entry = customtkinter.CTkEntry(frame, width=40)
        self.motor_idx_entry.grid(row=1, column=1)
        self.motor_throttle_slider = customtkinter.CTkSlider(frame, from_=0, to=1000)
        self.motor_throttle_slider.grid(row=2, column=0, columnspan=2, pady=10, sticky="ew")
        self.motor_throttle_slider.set(0)
        test_button = customtkinter.CTkButton(frame, text="Test Motor", command=self._send_motor_test_command)
        test_button.grid(row=2, column=2, padx=5)

    def _create_motor_layout_frame(self):
        frame = customtkinter.CTkFrame(self.mid_frame)
        frame.pack(pady=10, padx=10, fill="x")
        customtkinter.CTkLabel(frame, text="Motor Pin Layout").grid(row=0, column=0, columnspan=4)
        self.layout_entries = {}
        for i, pos in enumerate(["FL", "FR", "RL", "RR"]):
            customtkinter.CTkLabel(frame, text=pos).grid(row=1, column=i)
            entry = customtkinter.CTkEntry(frame, width=40)
            entry.grid(row=2, column=i, padx=5, pady=5)
            self.layout_entries[pos] = entry
        layout_button = customtkinter.CTkButton(frame, text="Set Layout", command=self._send_motor_layout)
        layout_button.grid(row=3, column=0, columnspan=4, pady=10)

    def _create_graphs(self):
        # Setup Matplotlib Figures
        self.fig, (self.ax_pid, self.ax_fft) = plt.subplots(2, 1, figsize=(6, 8))
        self.fig.tight_layout(pad=3.0)
        
        # PID Graph Setup
        self.ax_pid.set_title("Live PID Loop Outputs")
        self.ax_pid.set_xlabel("Time (s)")
        self.ax_pid.set_ylabel("Control Effort")
        self.pid_lines = {
            'roll':  self.ax_pid.plot([], [], 'r-', label='Roll Out')[0],
            'pitch': self.ax_pid.plot([], [], 'g-', label='Pitch Out')[0],
            'yaw':   self.ax_pid.plot([], [], 'b-', label='Yaw Out')[0]
        }
        self.ax_pid.legend(loc='upper left', fontsize='small')
        
        # FFT Graph Setup (Vibration Analysis)
        self.ax_fft.set_title("Vibration Analysis (Gyro FFT)")
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.set_ylabel("Amplitude")
        self.ax_fft.set_xlim(0, 200) # Focus on realistically achievable resonance
        self.ax_fft.set_ylim(0, 100)
        self.fft_lines = {
            'x': self.ax_fft.plot([], [], 'r-', label='Gyro X')[0],
            'y': self.ax_fft.plot([], [], 'g-', label='Gyro Y')[0],
            'z': self.ax_fft.plot([], [], 'b-', label='Gyro Z')[0]
        }
        self.ax_fft.legend(loc='upper right', fontsize='small')

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        
        self._update_graphs() 
        
    def _toggle_auto_tune(self):
        self.auto_tune_enabled = self.auto_tune_switch.get()
        if self.auto_tune_enabled:
            print("Starting Gradient Descent (Twiddle) Auto-Tuning...")
            try:
                self.twiddle_p = [
                    float(self.pid_entries["Roll"]['P'].get()),
                    float(self.pid_entries["Roll"]['D'].get()),
                    float(self.pid_entries["Pitch"]['P'].get()),
                    float(self.pid_entries["Pitch"]['D'].get())
                ]
                self.twiddle_dp = [max(0.001, p * 0.1) for p in self.twiddle_p]
                self.twiddle_param_idx = 0
                self.twiddle_state = 0
                self.twiddle_best_cost = float('inf')
                self.twiddle_eval_samples = 0
                self.twiddle_accum_cost = 0.0
            except ValueError:
                self.auto_tune_enabled = False
                self.auto_tune_switch.deselect()
                print("Invalid PIDs to start tuning.")
        else:
            print("Auto-Tune Stopped.")

    def _toggle_arm(self):
        self.is_armed = not self.is_armed
        self.arm_button.configure(text="DISARM" if self.is_armed else "ARM", fg_color="green" if self.is_armed else "red")
    
    def _update_control(self, key, value):
        with self.data_lock: self.control_data[key] = float(value)
            
    def _send_pid_tunings(self):
        try:
            p_roll, i_roll, d_roll = float(self.pid_entries["Roll"]['P'].get()), float(self.pid_entries["Roll"]['I'].get()), float(self.pid_entries["Roll"]['D'].get())
            p_pitch, i_pitch, d_pitch = float(self.pid_entries["Pitch"]['P'].get()), float(self.pid_entries["Pitch"]['I'].get()), float(self.pid_entries["Pitch"]['D'].get())
            p_yaw, i_yaw, d_yaw = float(self.pid_entries["Yaw"]['P'].get()), float(self.pid_entries["Yaw"]['I'].get()), float(self.pid_entries["Yaw"]['D'].get())
            packet = struct.pack('<Bfffffffff', ord('p'), p_roll, i_roll, d_roll, p_pitch, i_pitch, d_pitch, p_yaw, i_yaw, d_yaw)
            print(f"[GS TX -> p] PIDs Roll({p_roll},{i_roll},{d_roll}) Pitch({p_pitch},{i_pitch},{d_pitch}) Yaw({p_yaw},{i_yaw},{d_yaw})")
            self._async_send(packet)
        except ValueError: print("Invalid PID value.")

    def _send_dlpf(self, value):
        try:
            alpha = float(value)
            packet = struct.pack('<Bf', ord('f'), alpha)
            print(f"[GS TX -> f] DLPF Alpha={alpha}")
            self._async_send(packet)
        except ValueError: print("Invalid Filter value.")

    def _send_motor_test_command(self):
        try:
            m_idx, thr = int(self.motor_idx_entry.get()), int(self.motor_throttle_slider.get())
            packet = struct.pack('<BHH', ord('m'), m_idx, thr)
            print(f"[GS TX -> m] Motor {m_idx} Thr={thr}")
            self._async_send(packet)
        except ValueError: print("Invalid motor index.")

    def _send_motor_layout(self):
        try:
            fl, fr, rl, rr = int(self.layout_entries["FL"].get()), int(self.layout_entries["FR"].get()), int(self.layout_entries["RL"].get()), int(self.layout_entries["RR"].get())
            packet = struct.pack('<Bbbbb', ord('l'), fl, fr, rl, rr)
            print(f"[GS TX -> l] Layout FL={fl} FR={fr} RL={rl} RR={rr}")
            self._async_send(packet)
        except ValueError: print("Invalid layout indices.")
    
    def _send_gyro_calibration_command(self):
        packet = struct.pack('<B', ord('g'))
        print(f"[GS TX -> g] Gyro Calibration")
        self._async_send(packet)
        
    def _send_mag_calibration_command(self):
        packet = struct.pack('<B', ord('x'))
        print(f"[GS TX -> x] Mag Calibration")
        self._async_send(packet)

    def _async_send(self, packet):
        if self.sock and self.drone_ip:
            try:
                self.sock.sendto(packet, (self.drone_ip, 5000))
            except Exception as e:
                print(f"UDP Send Error: {e}")

    def _run_udp_loop(self):
        """ UDP Discovery & Communication Loop """
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.sock.bind(('', 5000))
        self.sock.settimeout(0.1)
        
        print("UDP: Listening for UAV Heartbeat...")
        
        while self.is_running:
            try:
                # 1. Discovery/Re-discovery
                if not self.drone_ip:
                    try:
                        self.sock.sendto(b"UAV-GS-PING", ('255.255.255.255', 5000))
                    except: pass
                    
                    try:
                        data, addr = self.sock.recvfrom(128)
                        if data == b"UAV-HEARTBEAT":
                            self.drone_ip = addr[0]
                            print(f"UDP: Discovered Drone at {self.drone_ip}")
                            self.gui_queue.put_nowait((self._safe_update_status_label, ("Connected",)))
                    except socket.timeout:
                        pass
                    continue

                # 2. Control Loop (TX)
                with self.data_lock:
                    r = max(-1.0, min(1.0, self.control_data['r'] + self.trims['r_trim']))
                    p = max(-1.0, min(1.0, self.control_data['p'] + self.trims['p_trim']))
                    y = max(-1.0, min(1.0, self.control_data['y'] + self.trims['y_trim']))
                    t = self.control_data['t']
                
                packet = struct.pack('<BBffff', ord('c'), self.is_armed, r, p, y, t)
                self.sock.sendto(packet, (self.drone_ip, 5000))

                # 3. Receive Telemetry (RX) - Multiple if queued
                for _ in range(5):
                    try:
                        data, addr = self.sock.recvfrom(512)
                        if addr[0] == self.drone_ip:
                            self._telemetry_callback(None, data)
                    except socket.timeout:
                        break

                time.sleep(0.02) # 50Hz Loop

            except socket.timeout:
                continue
            except Exception as e:
                if self.is_running:
                    print(f"UDP Loop Error: {e}")
                time.sleep(1.0)
                self.drone_ip = None # Trigger re-discovery

    def _safe_update_status_label(self, status):
         # If I had a status label, I'd update it here. 
         # The current UI uses the telemetry_label for connection msgs too.
         pass

    def _safe_update_telemetry_label(self, text):
        if self.is_running:
            try:
                self.telemetry_label.configure(text=text)
            except Exception:
                pass

    def _telemetry_callback(self, handle, data):
        # Expected new size: 1 ('t') + 36 (IMU 9x4) + 12 (3 PID Outputs) + 4 (dt) = 53 bytes
        if len(data) >= 53 and data[0] == ord('t'):
            try:
                # Unpack 9 floats (IMU), 3 floats (PIDs), 1 float (dt)
                unpacked = struct.unpack('<Bfffffffffffff', data[:53])
                _, ax, ay, az, gx, gy, gz, mx, my, mz, r_out, p_out, y_out, loop_dt = unpacked
                
                hz = 1.0 / loop_dt if loop_dt > 0.0 else 0.0
                text = f"Acc: [{ax:.2f}, {ay:.2f}, {az:.2f}]\n"
                text += f"Gyr: [{gx:.2f}, {gy:.2f}, {gz:.2f}]\n"
                text += f"Mag: [{mx:.1f}, {my:.1f}, {mz:.1f}]\n"
                text += f"OUT: R:{r_out:.1f} P:{p_out:.1f} Y:{y_out:.1f}\n"
                text += f"PID Loop: {loop_dt*1000:.2f}ms ({hz:.0f}Hz)"
                if self.is_running:
                    self.gui_queue.put_nowait((self._safe_update_telemetry_label, (text,)))
                
                # Append data for graphs
                with self.data_lock:
                    current_t = time.time() - self.start_time
                    self.time_data.append(current_t)
                    self.pid_history['roll'].append(r_out)
                    self.pid_history['pitch'].append(p_out)
                    self.pid_history['yaw'].append(y_out)
                    
                    self.gyro_x_hist.append(gx)
                    self.gyro_y_hist.append(gy)
                    self.gyro_z_hist.append(gz)
                    
                    # Basic Auto-Tune Logic (Detect Sluggishness)
                    if self.auto_tune_enabled:
                        self._process_auto_tune(gx, gy, gz)

            except Exception as e:
                print(f"Telemetry unpack error: {e}")

    def _process_auto_tune(self, gx, gy, gz):
        if not hasattr(self, 'pid_entries') or not hasattr(self, 'twiddle_state'):
            return
            
        EVAL_WINDOW = 25 # ~1 sec evaluation window at 25Hz telemetry rate
        
        # Calculate instantaneous tracking error
        r_target, p_target = self.control_data['r'] * 200, self.control_data['p'] * 200
        err_r = (r_target - gx)**2
        err_p = (p_target - gy)**2
        
        self.twiddle_accum_cost += (err_r + err_p)
        self.twiddle_eval_samples += 1
        
        if self.twiddle_eval_samples < EVAL_WINDOW:
            return
            
        # End of window: compute cost with a strong penalty for jitter (gyro variance)
        with self.data_lock:
            recent_gx = list(self.gyro_x_hist)[-EVAL_WINDOW:]
            recent_gy = list(self.gyro_y_hist)[-EVAL_WINDOW:]
            var_gx = np.var(recent_gx) if len(recent_gx) > 0 else 0
            var_gy = np.var(recent_gy) if len(recent_gy) > 0 else 0
            
        mse = self.twiddle_accum_cost / EVAL_WINDOW
        # Jitter cost is heavily prioritized to stop oscillations (10.0 penalty weight)
        cost = mse + 10.0 * (var_gx + var_gy)
        
        self.twiddle_accum_cost = 0.0
        self.twiddle_eval_samples = 0
        p_idx = self.twiddle_param_idx
        
        if self.twiddle_best_cost == float('inf'):
            self.twiddle_best_cost = cost
            self.twiddle_p[p_idx] += self.twiddle_dp[p_idx]
            self.twiddle_state = 1
            self._apply_twiddle_pids()
            return
            
        if self.twiddle_state == 1:
            if cost < self.twiddle_best_cost:
                self.twiddle_best_cost = cost
                self.twiddle_dp[p_idx] *= 1.1
                self._next_twiddle_param()
            else:
                self.twiddle_p[p_idx] -= 2.0 * self.twiddle_dp[p_idx]
                self.twiddle_state = 2
                self._apply_twiddle_pids()
                
        elif self.twiddle_state == 2:
            if cost < self.twiddle_best_cost:
                self.twiddle_best_cost = cost
                self.twiddle_dp[p_idx] *= 1.05
                self._next_twiddle_param()
            else:
                self.twiddle_p[p_idx] += self.twiddle_dp[p_idx]
                self.twiddle_dp[p_idx] *= 0.9
                self._next_twiddle_param()
                
    def _next_twiddle_param(self):
        self.twiddle_param_idx = (self.twiddle_param_idx + 1) % 4
        p_idx = self.twiddle_param_idx
        self.twiddle_p[p_idx] += self.twiddle_dp[p_idx]
        self.twiddle_state = 1
        self._apply_twiddle_pids()
        
    def _apply_twiddle_pids(self):
        # Constrain parameters to avoid negative values
        self.twiddle_p = [max(0.0001, x) for x in self.twiddle_p]
        rp, rd, pp, pd = self.twiddle_p
        if self.is_running:
            self.gui_queue.put_nowait((self._safe_update_pid_ui_and_send, (round(rp, 4), round(rd, 4), round(pp, 4), round(pd, 4))))
            
    def _safe_update_pid_ui_and_send(self, rp, rd, pp, pd):
        if self.is_running:
            try:
                self._update_pid_ui_and_send(rp, rd, pp, pd)
            except Exception:
                pass

    def _update_pid_ui_and_send(self, rp, rd, pp, pd):
        if not hasattr(self, 'pid_entries'): return
        
        self.pid_entries["Roll"]['P'].delete(0, 'end')
        self.pid_entries["Roll"]['P'].insert(0, str(rp))
        
        self.pid_entries["Roll"]['D'].delete(0, 'end')
        self.pid_entries["Roll"]['D'].insert(0, str(rd))
        
        self.pid_entries["Pitch"]['P'].delete(0, 'end')
        self.pid_entries["Pitch"]['P'].insert(0, str(pp))
        
        self.pid_entries["Pitch"]['D'].delete(0, 'end')
        self.pid_entries["Pitch"]['D'].insert(0, str(pd))
        
        self._send_pid_tunings()
    def _update_graphs(self):
        if not self.is_running: return
        if len(self.time_data) > 2:
            try:
                with self.data_lock:
                    t_list = list(self.time_data)
                    self.pid_lines['roll'].set_data(t_list, list(self.pid_history['roll']))
                    self.pid_lines['pitch'].set_data(t_list, list(self.pid_history['pitch']))
                    self.pid_lines['yaw'].set_data(t_list, list(self.pid_history['yaw']))
                    self.ax_pid.relim()
                    self.ax_pid.autoscale_view(scalex=True, scaley=True)
                    
                if len(self.gyro_x_hist) == self.FFT_SAMPLES:
                    with self.data_lock:
                        # Perform FFT on detrended gyro data
                        dt = 0.04 # approx 25Hz telemetry rate for now, ideal 1000Hz via internal block
                        freqs = np.fft.rfftfreq(self.FFT_SAMPLES, d=dt)
                        
                        fft_x = np.abs(np.fft.rfft(list(self.gyro_x_hist) - np.mean(self.gyro_x_hist)))
                        fft_y = np.abs(np.fft.rfft(list(self.gyro_y_hist) - np.mean(self.gyro_y_hist)))
                        fft_z = np.abs(np.fft.rfft(list(self.gyro_z_hist) - np.mean(self.gyro_z_hist)))
                        
                        self.fft_lines['x'].set_data(freqs, fft_x)
                        self.fft_lines['y'].set_data(freqs, fft_y)
                        self.fft_lines['z'].set_data(freqs, fft_z)
                        
                        self.ax_fft.relim()
                        self.ax_fft.autoscale_view(scalex=True, scaley=True)

                self.canvas.draw_idle()
            except Exception:
                pass
        
        # Schedule next update at ~10Hz
        if self.is_running:
            self.after(100, self._update_graphs)

    def _on_closing(self):
        self.is_running = False
        self.stop_event.set()
        try:
            self.destroy()
        except Exception:
            pass

if __name__ == "__main__":
    App().mainloop()
