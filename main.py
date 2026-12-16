import multiprocessing
import matplotlib.pyplot as plt
import numpy as np
import pandas
from muselsl import list_muses, stream, record
from pylsl import StreamInlet, resolve_byprop





def run_muse_stream(address):
    """Background worker function to handle the blocking Muse stream."""
    stream(address)


if __name__ == '__main__':
    # 1. Discover the Muse headset directly in Python
    print("Scanning for Muse devices...")
    muses = list_muses()
    if not muses:
        raise RuntimeError("No Muse devices found. Ensure Bluetooth is on and the headset is in pairing mode.")

    muse_address = muses[0]['address']
    print(f"Found {muses[0]['name']} ({muse_address}). Starting background stream...")

    # 2. Start the LSL stream in a separate background process
    stream_process = multiprocessing.Process(target=run_muse_stream, args=(muse_address,), daemon=True)
    stream_process.start()


    # 3. Connect to the newly created LSL EEG stream
    print("Waiting for LSL stream to initialize...")
    streams = resolve_byprop('type', 'EEG', timeout=15)
    if not streams:
        stream_process.terminate()
        raise RuntimeError("Timed out waiting for the EEG stream to start.")

    inlet = StreamInlet(streams[0])

    # 4. Set up the rolling data buffer (5 seconds at 256 Hz)
    sfreq = 256
    window_seconds = 5
    buffer_size = sfreq * window_seconds
    channels = ['TP9', 'AF7', 'AF8', 'TP10']
    data_buffer = np.zeros((buffer_size, len(channels)))
    noise_buffer = np.zeros((buffer_size, len(channels)))

    # 5. Initialize the real-time Matplotlib window
    plt.ion()
    fig, axes = plt.subplots(len(channels), 1, sharex=True, figsize=(10, 6))
    lines = {}
    for key in ["raw"]:
        lines[key] = []
        for i, ax in enumerate(axes):
            line, = ax.plot(data_buffer[:, i])
            ax.set_ylabel(f"{channels[i]} (µV)")
            ax.set_ylim(-500, 500)
            lines[key].append(line)

    axes[-1].set_xlabel("Samples (256 Hz)")

    fig2, axes2 = plt.subplots(len(channels), 1, sharex=True, figsize=(10, 6))
    lines2 = {}
    for key in ["noi"]:
        lines2[key] = []
        for i, ax in enumerate(axes2):
            line, = ax.plot(data_buffer[:, i])
            ax.set_ylabel(f"{channels[i]} (µV)")
            ax.set_ylim(-500, 500)
            lines2[key].append(line)

    axes2[-1].set_xlabel("Samples (256 Hz)")
    plt.tight_layout()
    record(duration=60, filename='recording.csv')

    # 6. Pull chunks and update the graph until the window is closed
    print("Plotting live EEG data. Close the graph window to stop.")
    try:
        while plt.fignum_exists(fig.number):
            chunk, timestamps = inlet.pull_chunk(timeout=0.05)
            if chunk:
                chunk = np.array(chunk)[:, :4]
                n_samples = chunk.shape[0]

                data_buffer = np.roll(data_buffer, -n_samples, axis=0)
                data_buffer[-n_samples:, :] = chunk

                av = np.mean(chunk[-10:], axis=0)
                noise = np.mean(chunk[-10:] - av, axis=0)

                noise_buffer = np.roll(noise_buffer, -10, axis=0)
                for i in range(10):
                    noise_buffer[-i-1] = noise


                for i, line in enumerate(lines["raw"]):
                    line.set_ydata(data_buffer[:, i])

                for i, line in enumerate(lines2["noi"]):
                    line.set_ydata(noise_buffer[:, i])


            plt.pause(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        # Cleanly shut down the background stream when the plot closes
        print("Closing stream...")
        stream_process.terminate()
        stream_process.join()