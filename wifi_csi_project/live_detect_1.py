"""Live CSI presence detector that ALSO records a labeled CSV for ML training.

Usage:   python live_detect.py COM4 [baud] [room_name]
Install: pip install pyserial numpy matplotlib

Keep the room EMPTY for the first 10 seconds (calibration, saved as 'empty').
Then click the plot window and press a key to set the label of what is happening NOW:
    e = empty     p = present (standing/sitting still)     m = moving     u = unlabeled
Each time you change the label a new interval_id starts.
Output: data/live/<room>_<session>.csv  (compatible with train_model.py)
"""
import sys, os, csv, time, collections
from datetime import datetime
import numpy as np
import serial
import matplotlib.pyplot as plt

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM4"
BAUD = int(sys.argv[2]) if len(sys.argv) > 2 else 115200   # use 921600 if you set it in menuconfig
ROOM = sys.argv[3] if len(sys.argv) > 3 else "room1"
WINDOW = 25          # packets per window (lower = works with slower packet rates)
CAL_SECONDS = 15
SENSITIVITY = 5
FLUSH_EVERY = 50

KEYS = {"e": "empty", "p": "present", "m": "moving", "u": "unlabeled"}
DEFAULT_COLS = ["type", "id", "mac", "rssi", "rate", "sig_mode", "mcs", "bandwidth",
                "noise_floor", "channel", "secondary_channel", "local_timestamp", "sig_len", "len"]

# ---------------------------------------------------------------- output file
session_id = datetime.now().strftime("session_%Y%m%d_%H%M%S")
os.makedirs("data/live", exist_ok=True)
out_path = f"data/live/{ROOM}_{session_id}.csv"
fh = open(out_path, "w", newline="", encoding="utf-8")
writer = csv.writer(fh)
writer.writerow(["pc_time", "session_id", "receiver_id", "interval_id", "label",
                 "rssi", "channel", "local_timestamp", "len", "csi_data"])
rows_written = 0

state = {"label": "empty", "interval": 0}


def on_key(event):
    k = (event.key or "").lower()
    if k in KEYS and KEYS[k] != state["label"]:
        state["label"] = KEYS[k]
        state["interval"] += 1
        print(f"--> label = {state['label']} (interval {state['interval']})")


# ---------------------------------------------------------------- serial parsing
# Open with DTR/RTS held low so the board is not reset / held in boot mode when the port opens
ser = serial.Serial()
ser.port = PORT
ser.baudrate = BAUD
ser.timeout = 1
ser.dtr = False
ser.rts = False
ser.open()
cols = list(DEFAULT_COLS)
last_lines = collections.deque(maxlen=5)   # for diagnostics


def read_packet():
    """Return (amplitude array, record dict) or None."""
    global cols
    line = ser.readline().decode(errors="ignore").strip()
    if line:
        last_lines.append(line[:120])
    if line.startswith("type,"):
        cols = line.split(",")[:-1] if line.endswith("data") else line.split(",")
        return None
    if not line.startswith("CSI_DATA") or "[" not in line:
        return None
    try:
        head, rest = line.split('"[', 1) if '"[' in line else line.split("[", 1)
        arr = rest.split("]")[0]
        vals = np.array(arr.replace(" ", ",").split(","), dtype=float) if arr else np.array([])
        vals = vals[~np.isnan(vals)]
        if len(vals) < 4 or len(vals) % 2:
            return None
        fields = head.rstrip(",").split(",")
        rec = dict(zip(cols, fields))
        im, re = vals[0::2], vals[1::2]
        amp = np.sqrt(re ** 2 + im ** 2)
        rec["csi_data"] = "[" + ",".join(str(int(v)) for v in vals) + "]"
        return amp, rec
    except Exception:
        return None


def save(rec):
    global rows_written
    writer.writerow([datetime.now().isoformat(timespec="milliseconds"), session_id, ROOM,
                     state["interval"], state["label"],
                     rec.get("rssi", ""), rec.get("channel", ""), rec.get("local_timestamp", ""),
                     rec.get("len", ""), rec["csi_data"]])
    rows_written += 1
    if rows_written % FLUSH_EVERY == 0:
        fh.flush()


def score_of(buf):
    return float(np.mean(np.std(np.array(buf), axis=0)))


# ---------------------------------------------------------------- calibration
buf = collections.deque(maxlen=WINDOW)
print(f"[{ROOM}] Recording to {out_path}")
print(f"Calibrating {CAL_SECONDS}s - keep the room EMPTY...")
cal, t0, n_pkts, rssis = [], time.time(), 0, []
while time.time() - t0 < CAL_SECONDS:
    pkt = read_packet()
    if pkt is None:
        continue
    amp, rec = pkt
    save(rec)                                   # calibration data is labeled 'empty'
    n_pkts += 1
    try:
        rssis.append(float(rec.get('rssi', 0)))
    except ValueError:
        pass
    if buf and len(amp) != len(buf[0]):
        buf.clear()
    buf.append(amp)
    if len(buf) == WINDOW:
        cal.append(score_of(buf))

elapsed = max(time.time() - t0, 1e-6)
rate = n_pkts / elapsed
avg_rssi = sum(rssis) / len(rssis) if rssis else 0
print(f"Packets: {n_pkts} in {elapsed:.0f}s = {rate:.1f}/s, average RSSI {avg_rssi:.0f} dBm")
if n_pkts and (rate < 30 or avg_rssi < -80):
    print("WARNING: signal is weak or packets are sparse. Move the sender and receiver closer "
          "(1-3 m, clear line of sight). Good RSSI is about -40 to -65 dBm and ~100 packets/s.")
if len(cal) < 5:
    fh.close()
    print("What the serial port actually sent (last lines):")
    for l in last_lines:
        print("   ", repr(l))
    if not last_lines:
        print("    (nothing at all: wrong COM port, board not running, or sender off)")
    else:
        print("    Garbled text means the BAUD RATE is wrong. Try 921600.")
    sys.exit("No CSI data received.")

base, spread = np.mean(cal), max(np.std(cal), 1e-3)
thresh = base + SENSITIVITY * spread
print(f"Baseline {base:.2f}  threshold {thresh:.2f}")
print("Click the plot and press e / p / m / u to label. Close the window to stop and save.")

# ---------------------------------------------------------------- live loop
AUTO = len(sys.argv) > 4 and sys.argv[4].lower() == "auto"
GET_READY, SEG = 8, 45                      # seconds to get into position, seconds recorded per state
SCHEDULE = ["empty", "present", "moving"] * 3
t_live = time.time()
phase_txt = ""


def auto_update():
    """Switch the recording label automatically. Returns False when the schedule is finished."""
    global phase_txt
    t = time.time() - t_live
    idx = int(t // (GET_READY + SEG))
    if idx >= len(SCHEDULE):
        return False
    within = t - idx * (GET_READY + SEG)
    if within < GET_READY:
        want = "unlabeled"
        phase_txt = f"GET READY: {SCHEDULE[idx]} in {int(GET_READY - within) + 1}s"
    else:
        want = SCHEDULE[idx]
        phase_txt = f"NOW: {want.upper()} ({int(GET_READY + SEG - within)}s left)"
    if want != state["label"]:
        state["label"] = want
        state["interval"] += 1
        print(f"--> {phase_txt}")
    return True


if AUTO:
    print(f"AUTO mode: {len(SCHEDULE)} segments x {SEG}s (+{GET_READY}s get-ready each). "
          "empty = nobody in the room, present = stand/sit STILL in the room, moving = walk around.")

scores = collections.deque(maxlen=300)
hold_until = 0.0
plt.ion()
fig, ax = plt.subplots(figsize=(9, 4))
fig.canvas.mpl_connect("key_press_event", on_key)

try:
    while plt.fignum_exists(fig.number):
        pkt = read_packet()
        if pkt is None:
            continue
        amp, rec = pkt
        if AUTO and not auto_update():
            print('Schedule finished.')
            break
        save(rec)
        if buf and len(amp) != len(buf[0]):
            buf.clear()
        buf.append(amp)
        if len(buf) < WINDOW:
            continue
        s = score_of(buf)
        scores.append(s)
        now = time.time()
        if s > thresh:
            hold_until = now + 2.0
        detected = now < hold_until

        if len(scores) % 5 == 0:
            ax.clear()
            ax.plot(scores)
            ax.axhline(thresh, color="r", ls="--", label="threshold")
            ax.set_title(f"{ROOM}: " + ("PERSON DETECTED" if detected else "EMPTY") +
                         f"\n{phase_txt}   | label: {state['label']}  rows: {rows_written}",
                         color="red" if detected else "green", fontsize=12)
            ax.set_ylabel("CSI variation")
            ax.legend(loc="upper left")
            plt.pause(0.001)
finally:
    fh.flush()
    fh.close()
    ser.close()
    print(f"Saved {rows_written} rows to {out_path}")
