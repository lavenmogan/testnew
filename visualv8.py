import os
import struct
import threading
import queue
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec


# =========================
# CONFIGURATION
# =========================
SEARCH_FOLDER = "."
SAMPLE_RATE = 10e6
FFT_SIZE = 2048
TIME_SAMPLES_TO_SHOW = 2000
SUPPORTED_EXTENSIONS = (".vita49", ".bin", ".iq", ".dat")

# Assumed packet structure from your original code
DEFAULT_PAYLOAD_OFFSET_BYTES = 12


# =========================
# DATA HELPERS
# =========================
def find_vita_files(folder="."):
    if not os.path.exists(folder):
        return []

    files = []
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(SUPPORTED_EXTENSIONS):
            files.append(os.path.join(folder, f))
    return files


def compute_spectrum(iq, sample_rate, nfft=2048):
    if len(iq) == 0:
        return np.array([]), np.array([])

    x = iq[:min(len(iq), nfft)]
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)), mode="constant")

    window = np.hanning(nfft)
    xw = x * window

    spectrum = np.fft.fftshift(np.fft.fft(xw, n=nfft))
    power_db = 20 * np.log10(np.abs(spectrum) + 1e-12)
    freq_mhz = np.fft.fftshift(np.fft.fftfreq(nfft, d=1 / sample_rate)) / 1e6

    return freq_mhz, power_db


def signal_stats(iq):
    if len(iq) == 0:
        return {}

    mag = np.abs(iq)
    power = mag ** 2

    return {
        "Num Samples": int(len(iq)),
        "I Mean": float(np.mean(np.real(iq))),
        "Q Mean": float(np.mean(np.imag(iq))),
        "I Std": float(np.std(np.real(iq))),
        "Q Std": float(np.std(np.imag(iq))),
        "Mag Mean": float(np.mean(mag)),
        "Mag Max": float(np.max(mag)),
        "Power Mean": float(np.mean(power)),
        "Power Max": float(np.max(power)),
    }


def iter_vita49_packets(file_path):
    """
    Yields raw packet bytes from a VITA49 file.

    Assumptions:
      - 4-byte header word
      - lower 16 bits of header = packet size in 32-bit words
      - packet_size_bytes includes the 4-byte header
    """
    with open(file_path, "rb") as f:
        while True:
            header = f.read(4)
            if not header or len(header) < 4:
                return

            header_word = struct.unpack(">I", header)[0]
            packet_size_words = header_word & 0xFFFF
            packet_size_bytes = packet_size_words * 4

            if packet_size_bytes < 16:
                continue

            remaining = packet_size_bytes - 4
            payload = f.read(remaining)
            if len(payload) < remaining:
                return

            yield header + payload


def read_vita49_batches(file_path, packets_per_batch=5, payload_offset_bytes=12):
    """
    Generator that yields:
      (raw_packet_bytes_batch, iq_batch)

    This lets us:
      - save the original packets to a file
      - also decode IQ for plotting
    """
    with open(file_path, "rb") as f:
        while True:
            raw_batch = bytearray()
            iq_batch = []

            for _ in range(packets_per_batch):
                header = f.read(4)
                if not header or len(header) < 4:
                    return

                header_word = struct.unpack(">I", header)[0]
                packet_size_words = header_word & 0xFFFF
                packet_size_bytes = packet_size_words * 4

                if packet_size_bytes < 16:
                    continue

                remaining = packet_size_bytes - 4
                payload = f.read(remaining)
                if len(payload) < remaining:
                    return

                raw_packet = header + payload
                raw_batch.extend(raw_packet)

                if len(payload) <= payload_offset_bytes:
                    continue

                data_payload = payload[payload_offset_bytes:]
                num_int16 = len(data_payload) // 2
                if num_int16 < 2:
                    continue

                samples = struct.unpack(f">{num_int16}h", data_payload[:num_int16 * 2])

                for i in range(0, len(samples) - 1, 2):
                    iq_batch.append(complex(samples[i], samples[i + 1]))

            if len(iq_batch) > 0:
                yield bytes(raw_batch), np.array(iq_batch, dtype=np.complex64)


# =========================
# UI CLASS
# =========================
class Vita49Viewer:
    def __init__(self, root):
        self.root = root
        self.root.title("VITA49 IQ Viewer - Streaming + Record")
        self.root.geometry("1600x920")
        self.root.configure(bg="#111827")

        # File selection
        self.current_file = tk.StringVar()
        self.status_text = tk.StringVar(value="Select a file and click Start Streaming")

        # Streaming controls
        self.batch_size_var = tk.IntVar(value=5)
        self.max_buffer_var = tk.IntVar(value=8192)
        self.update_ms_var = tk.IntVar(value=50)
        self.payload_offset_var = tk.IntVar(value=DEFAULT_PAYLOAD_OFFSET_BYTES)

        # Recording controls
        self.record_enabled = tk.BooleanVar(value=False)
        self.record_path_var = tk.StringVar(value="")

        # Zoom controls
        self.time_xmin = tk.IntVar(value=0)
        self.time_xmax = tk.IntVar(value=TIME_SAMPLES_TO_SHOW)
        self.time_ymin = tk.DoubleVar(value=-5000)
        self.time_ymax = tk.DoubleVar(value=5000)

        self.freq_xmin = tk.DoubleVar(value=-SAMPLE_RATE / 2 / 1e6)
        self.freq_xmax = tk.DoubleVar(value=SAMPLE_RATE / 2 / 1e6)
        self.freq_ymin = tk.DoubleVar(value=-120)
        self.freq_ymax = tk.DoubleVar(value=120)

        # Files
        self.files = find_vita_files(SEARCH_FOLDER)
        self.file_map = {os.path.basename(f): f for f in self.files}
        if self.files:
            self.current_file.set(self.files[0])

        # Buffers
        self.iq_buffer = np.array([], dtype=np.complex64)
        self.freq_mhz = np.array([])
        self.power_db = np.array([])
        self.stats = {}

        # Streaming state
        self.streaming = False
        self.stream_thread = None
        self.stream_queue = queue.Queue(maxsize=20)
        self.batch_gen = None
        self.record_fh = None

        self.build_ui()

    # =========================
    # UI
    # =========================
    def build_ui(self):
        top_bar = tk.Frame(self.root, bg="#111827")
        top_bar.pack(fill="x", padx=12, pady=8)

        tk.Label(
            top_bar,
            text="VITA49 File:",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 10, "bold")
        ).pack(side="left", padx=(0, 8))

        self.file_combo = ttk.Combobox(
            top_bar,
            textvariable=self.current_file,
            values=[os.path.basename(f) for f in self.files],
            width=45,
            state="readonly"
        )
        self.file_combo.pack(side="left", padx=(0, 8))
        self.file_combo.bind("<<ComboboxSelected>>", self.on_file_selected)

        tk.Button(
            top_bar,
            text="Browse USB / Local...",
            command=self.browse_file,
            bg="#2563eb",
            fg="white",
            relief="flat",
            padx=12,
            pady=4
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            top_bar,
            text="Start Streaming",
            command=self.start_streaming,
            bg="#16a34a",
            fg="white",
            relief="flat",
            padx=12,
            pady=4
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            top_bar,
            text="Stop",
            command=self.stop_streaming,
            bg="#ef4444",
            fg="white",
            relief="flat",
            padx=12,
            pady=4
        ).pack(side="left", padx=(0, 8))

        tk.Label(
            top_bar,
            text="Stream + record raw VITA-49 packets for later recall.",
            bg="#111827",
            fg="#cbd5e1",
            font=("Segoe UI", 9)
        ).pack(side="left", padx=12)

        main_frame = tk.Frame(self.root, bg="#111827")
        main_frame.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        plot_frame = tk.Frame(main_frame, bg="#111827")
        plot_frame.pack(side="left", fill="both", expand=True)

        self.fig = Figure(figsize=(12.5, 7.5), dpi=100, facecolor="#0f172a")
        self.gs = GridSpec(2, 1, figure=self.fig, height_ratios=[1, 1])

        self.ax_time = self.fig.add_subplot(self.gs[0, 0])
        self.ax_freq = self.fig.add_subplot(self.gs[1, 0])

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        self.toolbar.update()

        ctrl_frame = tk.Frame(main_frame, bg="#111827", width=360)
        ctrl_frame.pack(side="right", fill="y", padx=(10, 0))

        self.build_record_controls(ctrl_frame)
        self.build_stream_controls(ctrl_frame)
        self.build_zoom_controls(ctrl_frame)
        self.build_stats_panel(ctrl_frame)

        status_bar = tk.Label(
            self.root,
            textvariable=self.status_text,
            bg="#1f2937",
            fg="white",
            anchor="w",
            padx=10
        )
        status_bar.pack(fill="x", side="bottom")

    def build_record_controls(self, parent):
        box = tk.LabelFrame(
            parent,
            text="Record Settings",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=10
        )
        box.pack(fill="x", pady=(0, 12))

        tk.Checkbutton(
            box,
            text="Enable record to VITA49",
            variable=self.record_enabled,
            bg="#111827",
            fg="white",
            selectcolor="#111827",
            activebackground="#111827",
            activeforeground="white"
        ).pack(anchor="w")

        row = tk.Frame(box, bg="#111827")
        row.pack(fill="x", pady=(8, 0))

        tk.Entry(
            row,
            textvariable=self.record_path_var,
            width=28
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))

        tk.Button(
            row,
            text="Choose Output...",
            command=self.choose_record_path,
            bg="#2563eb",
            fg="white",
            relief="flat",
            padx=10,
            pady=3
        ).pack(side="left")

    def build_stream_controls(self, parent):
        box = tk.LabelFrame(
            parent,
            text="Streaming Settings",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=10
        )
        box.pack(fill="x", pady=(0, 12))

        tk.Label(box, text="Packets per batch", bg="#111827", fg="white").pack(anchor="w")
        tk.Spinbox(box, from_=1, to=100, textvariable=self.batch_size_var, width=10).pack(anchor="w", pady=(0, 8))

        tk.Label(box, text="Max buffer samples", bg="#111827", fg="white").pack(anchor="w")
        tk.Spinbox(box, from_=1024, to=1000000, increment=1024, textvariable=self.max_buffer_var, width=10).pack(anchor="w", pady=(0, 8))

        tk.Label(box, text="Update interval (ms)", bg="#111827", fg="white").pack(anchor="w")
        tk.Spinbox(box, from_=10, to=1000, increment=10, textvariable=self.update_ms_var, width=10).pack(anchor="w", pady=(0, 8))

        tk.Label(box, text="Payload offset bytes", bg="#111827", fg="white").pack(anchor="w")
        tk.Spinbox(box, from_=0, to=64, textvariable=self.payload_offset_var, width=10).pack(anchor="w", pady=(0, 8))

    def build_zoom_controls(self, parent):
        box = tk.LabelFrame(
            parent,
            text="Zoom Controls",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=10
        )
        box.pack(fill="x", pady=(0, 12))

        tk.Label(box, text="Time X Min", bg="#111827", fg="white").pack(anchor="w")
        self.time_xmin_scale = tk.Scale(
            box, from_=0, to=TIME_SAMPLES_TO_SHOW, resolution=1,
            orient="horizontal", variable=self.time_xmin,
            bg="#111827", fg="white", highlightthickness=0,
            command=lambda _: self.apply_zoom()
        )
        self.time_xmin_scale.pack(fill="x")

        tk.Label(box, text="Time X Max", bg="#111827", fg="white").pack(anchor="w")
        self.time_xmax_scale = tk.Scale(
            box, from_=0, to=TIME_SAMPLES_TO_SHOW, resolution=1,
            orient="horizontal", variable=self.time_xmax,
            bg="#111827", fg="white", highlightthickness=0,
            command=lambda _: self.apply_zoom()
        )
        self.time_xmax_scale.pack(fill="x")

        tk.Label(box, text="Time Y Min", bg="#111827", fg="white").pack(anchor="w")
        self.time_ymin_scale = tk.Scale(
            box, from_=-32768, to=32767, resolution=100,
            orient="horizontal", variable=self.time_ymin,
            bg="#111827", fg="white", highlightthickness=0,
            command=lambda _: self.apply_zoom()
        )
        self.time_ymin_scale.pack(fill="x")

        tk.Label(box, text="Time Y Max", bg="#111827", fg="white").pack(anchor="w")
        self.time_ymax_scale = tk.Scale(
            box, from_=-32768, to=32767, resolution=100,
            orient="horizontal", variable=self.time_ymax,
            bg="#111827", fg="white", highlightthickness=0,
            command=lambda _: self.apply_zoom()
        )
        self.time_ymax_scale.pack(fill="x")

        ttk.Separator(box, orient="horizontal").pack(fill="x", pady=8)

        tk.Label(box, text="Freq X Min (MHz)", bg="#111827", fg="white").pack(anchor="w")
        self.freq_xmin_scale = tk.Scale(
            box, from_=-SAMPLE_RATE / 2 / 1e6, to=SAMPLE_RATE / 2 / 1e6, resolution=0.1,
            orient="horizontal", variable=self.freq_xmin,
            bg="#111827", fg="white", highlightthickness=0,
            command=lambda _: self.apply_zoom()
        )
        self.freq_xmin_scale.pack(fill="x")

        tk.Label(box, text="Freq X Max (MHz)", bg="#111827", fg="white").pack(anchor="w")
        self.freq_xmax_scale = tk.Scale(
            box, from_=-SAMPLE_RATE / 2 / 1e6, to=SAMPLE_RATE / 2 / 1e6, resolution=0.1,
            orient="horizontal", variable=self.freq_xmax,
            bg="#111827", fg="white", highlightthickness=0,
            command=lambda _: self.apply_zoom()
        )
        self.freq_xmax_scale.pack(fill="x")

        tk.Label(box, text="Freq Y Min (dB)", bg="#111827", fg="white").pack(anchor="w")
        self.freq_ymin_scale = tk.Scale(
            box, from_=-200, to=50, resolution=1,
            orient="horizontal", variable=self.freq_ymin,
            bg="#111827", fg="white", highlightthickness=0,
            command=lambda _: self.apply_zoom()
        )
        self.freq_ymin_scale.pack(fill="x")

        tk.Label(box, text="Freq Y Max (dB)", bg="#111827", fg="white").pack(anchor="w")
        self.freq_ymax_scale = tk.Scale(
            box, from_=-200, to=50, resolution=1,
            orient="horizontal", variable=self.freq_ymax,
            bg="#111827", fg="white", highlightthickness=0,
            command=lambda _: self.apply_zoom()
        )
        self.freq_ymax_scale.pack(fill="x")

        tk.Button(
            box,
            text="Reset Zoom",
            command=self.reset_zoom,
            bg="#334155",
            fg="white",
            relief="flat",
            padx=10,
            pady=4
        ).pack(fill="x", pady=(10, 0))

    def build_stats_panel(self, parent):
        box = tk.LabelFrame(
            parent,
            text="Signal Summary",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=10
        )
        box.pack(fill="both", expand=True)

        self.stats_label = tk.Label(
            box,
            text="No file loaded.",
            justify="left",
            anchor="nw",
            bg="#1f2937",
            fg="white",
            font=("Consolas", 10),
            padx=10,
            pady=10
        )
        self.stats_label.pack(fill="both", expand=True)

    # =========================
    # FILE HANDLING
    # =========================
    def on_file_selected(self, event=None):
        selected_name = self.file_combo.get().strip()
        if selected_name in self.file_map:
            self.current_file.set(self.file_map[selected_name])
            self.status_text.set(f"Selected file: {self.file_map[selected_name]}")

    def browse_file(self):
        file_path = filedialog.askopenfilename(
            title="Select VITA49 File",
            filetypes=[
                ("VITA49 / Binary files", "*.vita49 *.bin *.iq *.dat"),
                ("All files", "*.*")
            ]
        )

        if file_path:
            self.current_file.set(file_path)
            self.status_text.set(f"Selected file: {file_path}")

            folder = os.path.dirname(file_path)
            self.files = find_vita_files(folder)
            self.file_map = {os.path.basename(f): f for f in self.files}
            self.file_combo["values"] = [os.path.basename(f) for f in self.files]

            selected_name = os.path.basename(file_path)
            if selected_name in self.file_map:
                self.file_combo.set(selected_name)

    def choose_record_path(self):
        output_path = filedialog.asksaveasfilename(
            title="Save VITA49 Output File",
            defaultextension=".vita49",
            filetypes=[
                ("VITA49 files", "*.vita49"),
                ("All files", "*.*")
            ]
        )
        if output_path:
            self.record_path_var.set(output_path)

    def resolve_file_path(self, raw_value):
        if not raw_value:
            return None

        raw_value = raw_value.strip()
        if not raw_value:
            return None

        if os.path.exists(raw_value):
            return os.path.abspath(raw_value)

        expanded = os.path.expandvars(os.path.expanduser(raw_value))
        if os.path.exists(expanded):
            return os.path.abspath(expanded)

        base = os.path.basename(raw_value)
        if base in self.file_map and os.path.exists(self.file_map[base]):
            return os.path.abspath(self.file_map[base])

        candidate = os.path.join(SEARCH_FOLDER, base)
        if os.path.exists(candidate):
            return os.path.abspath(candidate)

        candidate = os.path.join(os.getcwd(), base)
        if os.path.exists(candidate):
            return os.path.abspath(candidate)

        return None

    # =========================
    # STREAMING + RECORDING
    # =========================
    def start_streaming(self):
        if self.streaming:
            messagebox.showinfo("Streaming", "Streaming is already running.")
            return

        raw_value = self.current_file.get().strip()
        if not raw_value:
            messagebox.showwarning("No File Selected", "Please select a VITA49 file first.")
            return

        file_path = self.resolve_file_path(raw_value)
        if not file_path:
            messagebox.showerror(
                "File Not Found",
                f"Could not find file:\n{raw_value}\n\n"
                f"Tip:\n"
                f"- Use Browse to select the file directly\n"
                f"- Or make sure the dropdown stores the full path"
            )
            return

        if self.record_enabled.get():
            record_path = self.record_path_var.get().strip()
            if not record_path:
                messagebox.showwarning("No Output File", "Please choose an output file for recording.")
                return

            try:
                self.record_fh = open(record_path, "wb")
            except Exception as e:
                messagebox.showerror("Record Error", f"Could not open output file:\n{e}")
                return
        else:
            self.record_fh = None

        self.streaming = True
        self.iq_buffer = np.array([], dtype=np.complex64)
        self.freq_mhz = np.array([])
        self.power_db = np.array([])
        self.stats = {}
        self.status_text.set(f"Streaming started: {file_path}")

        self.batch_gen = read_vita49_batches(
            file_path,
            packets_per_batch=int(self.batch_size_var.get()),
            payload_offset_bytes=int(self.payload_offset_var.get())
        )

        self.stream_thread = threading.Thread(target=self.stream_worker, daemon=True)
        self.stream_thread.start()

        self.root.after(int(self.update_ms_var.get()), self.process_queue)

    def stop_streaming(self):
        self.streaming = False

        if self.record_fh:
            try:
                self.record_fh.flush()
                self.record_fh.close()
            except Exception:
                pass
            self.record_fh = None

        self.status_text.set("Streaming stopped.")

    def stream_worker(self):
        try:
            for raw_batch, iq_batch in self.batch_gen:
                if not self.streaming:
                    break

                # Save raw packet bytes to output file if recording is enabled
                if self.record_fh and raw_batch:
                    try:
                        self.record_fh.write(raw_batch)
                    except Exception as e:
                        self.stream_queue.put(e)
                        return

                try:
                    self.stream_queue.put(iq_batch, timeout=0.1)
                except queue.Full:
                    try:
                        self.stream_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.stream_queue.put(iq_batch, timeout=0.1)
                    except queue.Full:
                        pass

            self.stream_queue.put(None)

        except Exception as e:
            self.stream_queue.put(e)

    def process_queue(self):
        if not self.streaming and self.stream_queue.empty():
            return

        updated = False

        try:
            while True:
                item = self.stream_queue.get_nowait()

                if item is None:
                    self.streaming = False
                    if self.record_fh:
                        try:
                            self.record_fh.flush()
                            self.record_fh.close()
                        except Exception:
                            pass
                        self.record_fh = None
                    self.status_text.set("End of file reached.")
                    break

                if isinstance(item, Exception):
                    self.streaming = False
                    if self.record_fh:
                        try:
                            self.record_fh.close()
                        except Exception:
                            pass
                        self.record_fh = None
                    messagebox.showerror("Streaming Error", f"Streaming failed:\n{item}")
                    break

                batch = item

                self.iq_buffer = np.concatenate((self.iq_buffer, batch))
                max_buf = int(self.max_buffer_var.get())
                if len(self.iq_buffer) > max_buf:
                    self.iq_buffer = self.iq_buffer[-max_buf:]

                updated = True

        except queue.Empty:
            pass

        if updated and len(self.iq_buffer) > 0:
            self.freq_mhz, self.power_db = compute_spectrum(self.iq_buffer, SAMPLE_RATE, FFT_SIZE)
            self.stats = signal_stats(self.iq_buffer)

            self.configure_zoom_ranges()
            self.draw_plots()
            self.apply_zoom()

            self.status_text.set(
                f"Streaming... Buffer: {len(self.iq_buffer)} samples | "
                f"Packets/batch: {self.batch_size_var.get()} | "
                f"Recording: {'ON' if self.record_enabled.get() else 'OFF'}"
            )

        if self.streaming:
            self.root.after(int(self.update_ms_var.get()), self.process_queue)

    # =========================
    # PLOTTING
    # =========================
    def configure_zoom_ranges(self):
        n = min(len(self.iq_buffer), TIME_SAMPLES_TO_SHOW)
        self.time_xmin_scale.config(from_=0, to=max(1, n - 1))
        self.time_xmax_scale.config(from_=0, to=max(1, n - 1))
        self.time_xmin.set(0)
        self.time_xmax.set(max(1, n - 1))

        if len(self.iq_buffer) > 0:
            y_abs = max(
                np.max(np.abs(np.real(self.iq_buffer))),
                np.max(np.abs(np.imag(self.iq_buffer)))
            )
            y_abs = max(1000, float(y_abs))
        else:
            y_abs = 5000

        self.time_ymin_scale.config(from_=-y_abs, to=y_abs)
        self.time_ymax_scale.config(from_=-y_abs, to=y_abs)
        self.time_ymin.set(-y_abs)
        self.time_ymax.set(y_abs)

        if len(self.freq_mhz) > 0:
            fmin = float(np.min(self.freq_mhz))
            fmax = float(np.max(self.freq_mhz))
        else:
            fmin = -SAMPLE_RATE / 2 / 1e6
            fmax = SAMPLE_RATE / 2 / 1e6

        self.freq_xmin_scale.config(from_=fmin, to=fmax)
        self.freq_xmax_scale.config(from_=fmin, to=fmax)
        self.freq_xmin.set(fmin)
        self.freq_xmax.set(fmax)

        if len(self.power_db) > 0:
            pmin = float(np.min(self.power_db))
            pmax = float(np.max(self.power_db))
            pad = max(5.0, 0.1 * (pmax - pmin))
        else:
            pmin, pmax, pad = -120.0, 120.0, 10.0

        self.freq_ymin_scale.config(from_=pmin - 50, to=pmax + 50)
        self.freq_ymax_scale.config(from_=pmin - 50, to=pmax + 50)
        self.freq_ymin.set(pmin - pad)
        self.freq_ymax.set(pmax + pad)

    def draw_plots(self):
        time_i = np.real(self.iq_buffer[:TIME_SAMPLES_TO_SHOW])
        time_q = np.imag(self.iq_buffer[:TIME_SAMPLES_TO_SHOW])

        self.ax_time.clear()
        self.ax_freq.clear()

        self.ax_time.set_facecolor("#111827")
        self.ax_time.plot(time_i, color="#38bdf8", linewidth=1.2, label="I")
        self.ax_time.plot(time_q, color="#f472b6", linewidth=1.2, label="Q")
        self.ax_time.set_title("Time Domain (Sliding Window)", color="white", fontsize=12, pad=10)
        self.ax_time.set_xlabel("Sample Index", color="white")
        self.ax_time.set_ylabel("Amplitude", color="white")
        self.ax_time.tick_params(colors="white")
        self.ax_time.legend(facecolor="#1f2937", edgecolor="none", labelcolor="white")
        self.ax_time.grid(True, alpha=0.25)

        self.ax_freq.set_facecolor("#111827")
        if len(self.freq_mhz) > 0:
            self.ax_freq.plot(self.freq_mhz, self.power_db, color="#f59e0b", linewidth=1.4)

            pmin = float(np.min(self.power_db))
            pmax = float(np.max(self.power_db))
            pad = max(5.0, 0.1 * (pmax - pmin))
            self.ax_freq.set_ylim(pmin - pad, pmax + pad)

        self.ax_freq.set_title("Frequency Spectrum (Sliding Window)", color="white", fontsize=12, pad=10)
        self.ax_freq.set_xlabel("Frequency (MHz)", color="white")
        self.ax_freq.set_ylabel("Magnitude (dB)", color="white")
        self.ax_freq.tick_params(colors="white")
        self.ax_freq.grid(True, alpha=0.25)

        current_name = os.path.basename(self.current_file.get()) if self.current_file.get() else "No file"
        self.fig.suptitle(
            f"VITA49 IQ Signal Viewer - {current_name}",
            fontsize=16,
            fontweight="bold",
            color="white",
            y=0.98
        )

        self.fig.tight_layout(rect=[0, 0, 1, 0.95])
        self.canvas.draw_idle()

        if self.stats:
            stats_text = (
                f"File: {os.path.basename(self.current_file.get())}\n"
                f"{'-'*34}\n"
                f"Sample Rate: {SAMPLE_RATE/1e6:.2f} MHz\n"
                f"Buffer Samples: {self.stats['Num Samples']}\n"
                f"Packets / Batch: {self.batch_size_var.get()}\n"
                f"Max Buffer: {self.max_buffer_var.get()}\n"
                f"Update Interval: {self.update_ms_var.get()} ms\n"
                f"Recording: {'ON' if self.record_enabled.get() else 'OFF'}\n\n"
                f"I Mean: {self.stats['I Mean']:.2f}\n"
                f"Q Mean: {self.stats['Q Mean']:.2f}\n"
                f"I Std: {self.stats['I Std']:.2f}\n"
                f"Q Std: {self.stats['Q Std']:.2f}\n"
                f"Mag Mean: {self.stats['Mag Mean']:.2f}\n"
                f"Mag Max: {self.stats['Mag Max']:.2f}\n"
                f"Power Mean: {self.stats['Power Mean']:.2f}\n"
                f"Power Max: {self.stats['Power Max']:.2f}\n\n"
                f"Zoom Tips:\n"
                f"- Use sliders on the right\n"
                f"- Or use toolbar zoom/pan\n"
                f"- Home resets the view"
            )
            self.stats_label.config(text=stats_text)

    def apply_zoom(self):
        if len(self.iq_buffer) > 0:
            x1 = self.time_xmin.get()
            x2 = self.time_xmax.get()
            y1 = self.time_ymin.get()
            y2 = self.time_ymax.get()

            if x1 < x2:
                self.ax_time.set_xlim(x1, x2)
            if y1 < y2:
                self.ax_time.set_ylim(y1, y2)

        if len(self.freq_mhz) > 0:
            fx1 = self.freq_xmin.get()
            fx2 = self.freq_xmax.get()
            fy1 = self.freq_ymin.get()
            fy2 = self.freq_ymax.get()

            if fx1 < fx2:
                self.ax_freq.set_xlim(fx1, fx2)
            if fy1 < fy2:
                self.ax_freq.set_ylim(fy1, fy2)

        self.canvas.draw_idle()

    def reset_zoom(self):
        if len(self.iq_buffer) > 0:
            n = min(len(self.iq_buffer), TIME_SAMPLES_TO_SHOW)
            self.time_xmin.set(0)
            self.time_xmax.set(max(1, n - 1))

            y_abs = max(
                np.max(np.abs(np.real(self.iq_buffer))),
                np.max(np.abs(np.imag(self.iq_buffer)))
            )
            y_abs = max(1000, float(y_abs))
            self.time_ymin.set(-y_abs)
            self.time_ymax.set(y_abs)

        if len(self.freq_mhz) > 0:
            self.freq_xmin.set(float(np.min(self.freq_mhz)))
            self.freq_xmax.set(float(np.max(self.freq_mhz)))

            pmin = float(np.min(self.power_db))
            pmax = float(np.max(self.power_db))
            pad = max(5.0, 0.1 * (pmax - pmin))
            self.freq_ymin.set(pmin - pad)
            self.freq_ymax.set(pmax + pad)

        self.apply_zoom()


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    root = tk.Tk()
    style = ttk.Style()
    style.theme_use("clam")

    app = Vita49Viewer(root)
    root.mainloop()