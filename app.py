import threading
import webbrowser
import os

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError('缺少 numpy，请先执行 pip install -r requirements.txt 安装依赖') from exc

from flask import Flask, jsonify, render_template, request

try:
    from scipy.signal import butter, filtfilt, hilbert
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError('缺少 scipy，请先执行 pip install -r requirements.txt 安装依赖') from exc

app = Flask(__name__)
URL = 'http://127.0.0.1:5000'


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/source', methods=['GET'])
def source():
    try:
        base = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.abspath(__file__), 'r', encoding='utf-8') as f:
            py_source = f.read()
        with open(os.path.join(base, 'templates', 'index.html'), 'r', encoding='utf-8') as f:
            html_source = f.read()
        return jsonify({'py': py_source, 'html': html_source})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/simulate', methods=['POST'])
def simulate():
    try:
        data = request.get_json()
        mode = str(data['mode']).upper()
        fm = float(data['fm'])
        fc = float(data['fc'])
        Am = float(data['Am'])
        noise = float(data['noise'])
        phase_deg = float(data.get('phase_deg', 0))

        fs = 1000
        t = np.arange(2000) / fs
        pad = 1000
        t_ext = np.arange(-pad, len(t) + pad) / fs

        m_ext = Am * np.cos(2 * np.pi * fm * t_ext)
        m_hat_ext = np.imag(hilbert(m_ext))

        if mode == 'USB':
            s_ext = 0.5 * (m_ext * np.cos(2 * np.pi * fc * t_ext) - m_hat_ext * np.sin(2 * np.pi * fc * t_ext))
        elif mode == 'LSB':
            s_ext = 0.5 * (m_ext * np.cos(2 * np.pi * fc * t_ext) + m_hat_ext * np.sin(2 * np.pi * fc * t_ext))
        else:
            raise ValueError('mode must be USB or LSB')

        if noise > 0:
            noise_base = np.random.randn(len(t))
            noise_ext = noise_base[np.arange(-pad, len(t) + pad) % len(t)]
            s_ext = s_ext + noise * noise_ext

        phase_rad = phase_deg * np.pi / 180
        r_ext = s_ext * 2 * np.cos(2 * np.pi * fc * t_ext + phase_rad)
        Wn = max(3 * fm, 5)
        b, a = butter(4, Wn, btype='low', fs=fs)
        filtered_ext = filtfilt(b, a, r_ext)
        demod_ext = 2 * filtered_ext

        segment = slice(pad, pad + len(t))
        m = m_ext[segment]
        m_hat = m_hat_ext[segment]
        s = s_ext[segment]
        mixed = r_ext[segment]
        demod = demod_ext[segment]
        in_phase = m * np.cos(phase_rad)
        quadrature = m_hat * np.sin(phase_rad)

        dsb = m * np.cos(2 * np.pi * fc * t)
        N = len(t)
        freq = np.fft.rfftfreq(N, d=1 / fs)
        window = np.hanning(N)
        window_sum = np.sum(window)
        spec_m = np.abs(np.fft.rfft(m * window)) / window_sum * 2
        spec_dsb = np.abs(np.fft.rfft(dsb * window)) / window_sum * 2
        spec_ssb = np.abs(np.fft.rfft(s * window)) / window_sum * 2
        s_am = (1 + m) * np.cos(2 * np.pi * fc * t)
        spec_am = np.abs(np.fft.rfft(s_am * window)) / window_sum * 2

        carrier_idx = int(np.argmin(np.abs(freq - fc)))
        if mode == 'USB':
            wanted_idx = int(np.argmin(np.abs(freq - (fc + fm))))
            unwanted_idx = int(np.argmin(np.abs(freq - (fc - fm))))
        else:
            wanted_idx = int(np.argmin(np.abs(freq - (fc - fm))))
            unwanted_idx = int(np.argmin(np.abs(freq - (fc + fm))))
        eps = 1e-12
        carrier_suppression_db = 20 * np.log10(max(spec_am[carrier_idx], eps) / max(spec_ssb[carrier_idx], eps))
        sideband_suppression_db = 20 * np.log10(max(spec_ssb[wanted_idx], eps) / max(spec_ssb[unwanted_idx], eps))
        carrier_suppression_db = max(0.0, float(carrier_suppression_db))
        sideband_suppression_db = max(0.0, float(sideband_suppression_db))

        fmax = min(fc + 3 * fm + 5, fs / 2)
        mask = freq <= fmax
        freq = freq[mask]
        spec_m = spec_m[mask]
        spec_dsb = spec_dsb[mask]
        spec_ssb = spec_ssb[mask]
        spec_am = spec_am[mask]

        fstep = max(1, int(np.ceil(len(freq) / 250)))
        freq = freq[::fstep]
        spec_m = spec_m[::fstep]
        spec_dsb = spec_dsb[::fstep]
        spec_ssb = spec_ssb[::fstep]
        spec_am = spec_am[::fstep]

        t_out = np.linspace(0, 2, 667, endpoint=False)
        m_out = np.interp(t_out, t, m)
        m_hat_out = np.interp(t_out, t, m_hat)
        s_out = np.interp(t_out, t, s)
        mixed_out = np.interp(t_out, t, mixed)
        demod_out = np.interp(t_out, t, demod)
        in_phase_out = np.interp(t_out, t, in_phase)
        quadrature_out = np.interp(t_out, t, quadrature)

        return jsonify({
            't': np.round(t_out, 4).tolist(),
            'm': np.round(m_out, 4).tolist(),
            'm_hat': np.round(m_hat_out, 4).tolist(),
            's': np.round(s_out, 4).tolist(),
            'mixed': np.round(mixed_out, 4).tolist(),
            'demod': np.round(demod_out, 4).tolist(),
            'in_phase': np.round(in_phase_out, 4).tolist(),
            'quadrature': np.round(quadrature_out, 4).tolist(),
            'freq': np.round(freq, 4).tolist(),
            'spec_m': np.round(spec_m, 4).tolist(),
            'spec_dsb': np.round(spec_dsb, 4).tolist(),
            'spec_ssb': np.round(spec_ssb, 4).tolist(),
            'spec_am': np.round(spec_am, 4).tolist(),
            'carrier_freq': fc,
            'meta': {
                'mode': mode,
                'fm': fm,
                'fc': fc,
                'Am': Am,
                'bw_ssb': fm,
                'bw_dsb': 2 * fm,
                'phase_deg': phase_deg,
                'cos_phase': round(np.cos(phase_rad), 4),
                'carrier_suppression_db': round(carrier_suppression_db, 2),
                'sideband_suppression_db': round(sideband_suppression_db, 2),
            },
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    threading.Timer(1.0, webbrowser.open, args=(URL,)).start()
    app.run(host='127.0.0.1', port=5000)
