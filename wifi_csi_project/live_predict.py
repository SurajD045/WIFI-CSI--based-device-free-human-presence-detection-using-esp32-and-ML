"""Live room-state prediction using the model saved by train_model.py.

Usage:
    python live_predict.py COM8 921600 models\\model_room1_binary.joblib
Optional:
    --decim=N     keep every Nth packet (default: chosen automatically, see below)

Install: pip install pyserial numpy matplotlib scikit-learn joblib

The model was trained on recordings that averaged ~18 packets/s. Live packets can arrive
faster, so the script keeps every Nth packet to match that rate.
"""
import sys, time, collections
import numpy as np
import serial
import joblib
import matplotlib.pyplot as plt

args = [a for a in sys.argv[1:] if not a.startswith("--")]
PORT = args[0] if len(args) > 0 else "COM8"
BAUD = int(args[1]) if len(args) > 1 else 921600
MODEL_PATH = args[2] if len(args) > 2 else r"models\model_room1_binary.joblib"
DECIM_ARG = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--decim=")), None)

TRAIN_RATE = 18.0        # packets/s of the training recordings
PREDICT_EVERY = 8        # new kept packets between predictions
SMOOTH = 5               # majority vote over the last N predictions

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
WINDOW = bundle.get("window", bundle.get("window_size", 50))
MOTION_ONLY = bundle.get("motion_only", False)
SPECTRAL = bundle.get("spectral", False)
WITH_RSSI = bundle.get("with_rssi", False)
N_FEATURES = bundle.get("n_features")
print(f"Loaded {MODEL_PATH}: classes={bundle.get('labels')} window={WINDOW} "
      f"motion_only={MOTION_ONLY} spectral={SPECTRAL} with_rssi={WITH_RSSI}")


# ----- same feature code as train_model.py ---------------------------------
def parse_csi(arr_text):
    try:
        v = np.array([float(x) for x in arr_text.replace(" ", ",").split(",") if x != ""], dtype=np.float32)
    except ValueError:
        return None
    if len(v) < 4 or len(v) % 2:
        return None
    amp = np.sqrt(v[0::2] ** 2 + v[1::2] ** 2)
    nz = amp[amp > 0]
    return amp / nz.mean() if len(nz) else None


def window_features(amps, rssi):
    A = np.array(amps)
    per_sub_std = A.std(axis=0)
    total = A.mean(axis=1)
    diffs = np.abs(np.diff(A, axis=0))
    csi_feats = np.concatenate([
        *([] if MOTION_ONLY else [A.mean(axis=0)]),
        per_sub_std,
        [per_sub_std.mean(), per_sub_std.max(), total.mean(), total.std(), diffs.mean(), diffs.max()],
    ])
    if SPECTRAL:
        Xc = A - A.mean(axis=0)
        P = (np.abs(np.fft.rfft(Xc, axis=0)) ** 2).mean(axis=1)[1:]
        P = P / (P.sum() + 1e-9)
        csi_feats = np.concatenate([csi_feats, [b.sum() for b in np.array_split(P, 6)]])
    rssi_feats = np.array([rssi.mean(), rssi.std(), rssi.max() - rssi.min()])
    return np.concatenate([csi_feats, rssi_feats]) if WITH_RSSI else csi_feats


# ----- serial ----------------------------------------------------------------
ser = serial.Serial()
ser.port, ser.baudrate, ser.timeout = PORT, BAUD, 1
ser.dtr = False
ser.rts = False
ser.open()


def read_packet():
    line = ser.readline().decode(errors="ignore").strip()
    if not line.startswith("CSI_DATA") or "[" not in line:
        return None
    try:
        head, rest = line.split('"[', 1) if '"[' in line else line.split("[", 1)
        amp = parse_csi(rest.split("]")[0])
        if amp is None:
            return None
        rssi = float(head.rstrip(",").split(",")[3])
        return amp, rssi
    except Exception:
        return None


# ----- choose decimation ------------------------------------------------------
if DECIM_ARG:
    DECIM = DECIM_ARG
else:
    print("Measuring packet rate for 5 s ...")
    n, t0 = 0, time.time()
    while time.time() - t0 < 5:
        if read_packet() is not None:
            n += 1
    rate = n / 5.0
    if n == 0:
        sys.exit("No CSI packets. Close other programs using the port and check the sender is on.")
    DECIM = max(1, round(rate / TRAIN_RATE))
    print(f"Packet rate {rate:.0f}/s -> keeping every {DECIM}th packet (target ~{TRAIN_RATE:.0f}/s).")

COLORS = {"empty": "#2e9e5b", "occupied": "#d64545", "present": "#e0a030", "moving": "#d64545"}
ROOM = args[3] if len(args) > 3 else "Room 1"
HIST = 240

buf = collections.deque(maxlen=WINDOW)
votes = collections.deque(maxlen=SMOOTH)
motion_hist = collections.deque(maxlen=HIST)
rssi_hist = collections.deque(maxlen=HIST)
pred_hist = collections.deque(maxlen=HIST)
events = collections.deque(maxlen=7)
seen = since_pred = 0
shown, current = None, "collecting data"
last_draw, last_rate_t, last_rate_n, rate_now = 0.0, time.time(), 0, 0.0
started = time.time()

plt.ion()
fig = plt.figure(figsize=(11, 6.5))
try:
    fig.canvas.manager.set_window_title("WiFi CSI Presence Dashboard")
except Exception:
    pass
gs = fig.add_gridspec(3, 2, height_ratios=[1.4, 1, 1])
ax_status = fig.add_subplot(gs[0, :])
ax_motion = fig.add_subplot(gs[1, 0])
ax_rssi = fig.add_subplot(gs[1, 1])
ax_tl = fig.add_subplot(gs[2, 0])
ax_log = fig.add_subplot(gs[2, 1])
fig.subplots_adjust(hspace=0.6, wspace=0.25, left=0.07, right=0.97, top=0.94, bottom=0.08)


def draw():
    col = COLORS.get(current, "#555555")
    ax_status.clear()
    ax_status.axis("off")
    ax_status.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax_status.transAxes, color=col, alpha=0.15))
    ax_status.text(0.5, 0.64, current.upper(), ha="center", va="center", fontsize=44,
                   color=col, fontweight="bold", transform=ax_status.transAxes)
    parts = [ROOM]
    if rssi_hist:
        parts.append(f"RSSI {rssi_hist[-1]:.0f} dBm")
    parts.append(f"{rate_now:.0f} packets/s")
    parts.append(f"running {int(time.time() - started)} s")
    ax_status.text(0.5, 0.2, "   |   ".join(parts), ha="center", va="center", fontsize=12,
                   transform=ax_status.transAxes)

    ax_motion.clear()
    ax_motion.plot(list(motion_hist), color="#3b6fb6")
    ax_motion.set_title("Signal variation (higher = more movement)", fontsize=10)
    ax_motion.tick_params(labelbottom=False)

    ax_rssi.clear()
    ax_rssi.plot(list(rssi_hist), color="#7a5ea8")
    ax_rssi.set_title("RSSI (dBm)", fontsize=10)
    ax_rssi.tick_params(labelbottom=False)

    ax_tl.clear()
    n = len(pred_hist)
    if n:
        ax_tl.bar(range(n), [1] * n, width=1.0, color=[COLORS.get(p, "#888888") for p in pred_hist])
    ax_tl.set_xlim(0, HIST)
    ax_tl.set_yticks([])
    ax_tl.tick_params(labelbottom=False)
    ax_tl.set_title("Prediction timeline (green = empty, red = occupied)", fontsize=10)

    ax_log.clear()
    ax_log.axis("off")
    ax_log.set_title("Events", fontsize=10)
    lines = list(events) if events else ["(waiting for first prediction)"]
    ax_log.text(0.0, 0.95, "\n".join(lines), va="top", ha="left", fontsize=10, family="monospace",
                transform=ax_log.transAxes)
    plt.pause(0.001)


try:
    while plt.fignum_exists(fig.number):
        pkt = read_packet()
        if pkt is None:
            continue
        seen += 1
        if seen % DECIM:
            continue
        amp, rssi = pkt
        if buf and len(amp) != len(buf[0][0]):
            buf.clear()
        buf.append((amp, rssi))
        since_pred += 1

        if len(buf) == WINDOW and since_pred >= PREDICT_EVERY:
            since_pred = 0
            amps = [b[0] for b in buf]
            rs = np.array([b[1] for b in buf])
            f = window_features(amps, rs).reshape(1, -1)
            if N_FEATURES and f.shape[1] != N_FEATURES:
                sys.exit(f"Feature mismatch: model expects {N_FEATURES}, got {f.shape[1]} "
                         "(different CSI length or different model options).")
            votes.append(str(model.predict(f)[0]))
            current = collections.Counter(votes).most_common(1)[0][0]
            motion_hist.append(float(np.mean(np.std(np.array(amps), axis=0))))
            rssi_hist.append(float(rs.mean()))
            pred_hist.append(current)
            if current != shown:
                events.appendleft(f"{time.strftime('%H:%M:%S')}  ->  {current.upper()}")
                print(time.strftime("%H:%M:%S"), "->", current.upper())
                shown = current

        now = time.time()
        if now - last_draw > 0.5:
            dt = now - last_rate_t
            if dt >= 1.0:
                rate_now = (seen - last_rate_n) / dt
                last_rate_t, last_rate_n = now, seen
            last_draw = now
            draw()
finally:
    ser.close()
