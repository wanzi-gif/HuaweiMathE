# -*- coding: utf-8 -*-
"""
公共模块：数据加载、预处理与故障特征提取（对应论文第 3 章 / 问题一）

处理流程（与论文 3.2、3.3 节一致）：
  1. 源域数据筛选：只保留 2 马力、3 马力载荷（文件名含 _2 / _3）的样本，
     正常状态 N 的 4 个文件全部保留；按“就近传感器优先”原则取通道
     （驱动端试验取 DE，风扇端试验取 FE）。
  2. 统一重采样到 32 kHz（12k 上采样 8/3，48k 下采样 2/3，均为多相抗混叠重采样）。
  3. sym8 小波 5 层分解 + 中位数阈值软阈值去噪。
  4. 重叠滑动窗口分段：窗长 4096，步长 1024（重叠率 75%）。
  5. 每个样本段做 Z-score 标准化。
  6. 提取 15 维特征：
       时域 5 个：RMS、峭度、峰值因子、偏度、峰峰值
       频域 9 个：BPFO/BPFI/BSF 的 1~3 次谐波包络幅值
       时频域 1 个：小波包能量熵
"""
import os
import glob
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal
import pywt

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 路径与全局参数
# ----------------------------------------------------------------------------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CODE_DIR)
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
SOURCE_ROOT = os.path.join(DATA_ROOT, "源域数据集")
TARGET_ROOT = os.path.join(DATA_ROOT, "目标域数据集")
OUTPUT_DIR = os.path.join(CODE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CFG = dict(
    TARGET_SR=32000,          # 统一采样频率
    WIN_LENGTH=4096,          # 窗口长度
    HOP_LENGTH=1024,          # 步长（75% 重叠）
    WAVELET="sym8",           # 小波基
    DEC_LEVEL=5,              # 去噪分解层数
    WPT_LEVEL=3,              # 小波包分解层数
    BANDPASS=(2000, 15000),   # 包络分析带通滤波器截止频率
    HARMONICS=(1, 2, 3),      # 故障特征频率谐波次数
    HARMONIC_BAND=0.03,       # 谐波能量积分带宽（相对中心频率 ±3%）
    MIN_BAND_HZ=2.0,          # 最小积分半带宽（Hz）
    BUTTER_ORDER=10,
    TARGET_RPM=600.0,         # 目标域列车轴承转速（约 90 km/h）
)

# 轴承几何参数（表 1）：滚动体数 n、滚动体直径 d、节径 D（单位：英寸）
BEARING = {
    "DE": dict(n=9, d=0.3126, D=1.537),   # SKF6205 驱动端
    "FE": dict(n=9, d=0.2656, D=1.122),   # SKF6203 风扇端
}
# 目标域列车轴承按 SKF6205 几何参数近似
TARGET_BEARING = dict(n=9, d=0.3126, D=1.537)

FEATURE_NAMES = [
    "RMS", "Kurtosis", "Crest_Factor", "Skewness", "Peak_to_Peak",
    "Envelope_Kurtosis", "WPE_Entropy",
    "A_BPFO_1", "A_BPFO_2", "A_BPFO_3",
    "A_BPFI_1", "A_BPFI_2", "A_BPFI_3",
    "A_BSF_1", "A_BSF_2", "A_BSF_3",
    "R_BPFO", "R_BPFI", "R_BSF",
]

# 跨域迁移使用的幅值无关特征：去掉 RMS 与峰峰值，避免传感器增益/载荷差异主导对齐
TRANSFER_FEATURES = [f for f in FEATURE_NAMES if f not in ("RMS", "Peak_to_Peak")]

# 迁移诊断沿用的 15 维基线特征（逐段 Z-score 后提取，保证跨轴承跨转速稳定）
FEATURE_NAMES_LEGACY = [
    "RMS", "Kurtosis", "Crest_Factor", "Skewness", "Peak_to_Peak",
    "WPE_Entropy",
    "A_BPFO_1", "A_BPFO_2", "A_BPFO_3",
    "A_BPFI_1", "A_BPFI_2", "A_BPFI_3",
    "A_BSF_1", "A_BSF_2", "A_BSF_3",
]

FEATURE_NAMES_CN = {
    "RMS": "均方根",
    "Kurtosis": "峭度",
    "Crest_Factor": "峰值因子",
    "Skewness": "偏度",
    "Peak_to_Peak": "峰峰值",
    "Envelope_Kurtosis": "包络峭度",
    "WPE_Entropy": "小波包能量熵",
    "A_BPFO_1": "1×BPFO 频带能量", "A_BPFO_2": "2×BPFO 频带能量", "A_BPFO_3": "3×BPFO 频带能量",
    "A_BPFI_1": "1×BPFI 频带能量", "A_BPFI_2": "2×BPFI 频带能量", "A_BPFI_3": "3×BPFI 频带能量",
    "A_BSF_1": "1×BSF 频带能量", "A_BSF_2": "2×BSF 频带能量", "A_BSF_3": "3×BSF 频带能量",
    "R_BPFO": "BPFO 谐波能量占比", "R_BPFI": "BPFI 谐波能量占比", "R_BSF": "BSF 谐波能量占比",
}

# 类别编码（按字母顺序，与论文 t-SNE 图及问题三一致）
CLASS_NAMES = ["B", "IR", "N", "OR"]
LABEL_ENCODE = {name: i for i, name in enumerate(CLASS_NAMES)}
LABEL_DECODE = {i: name for name, i in LABEL_ENCODE.items()}


# ----------------------------------------------------------------------------
# 源域文件筛选
# ----------------------------------------------------------------------------
def classify_by_filename(filename: str) -> str:
    """按文件名判定故障类型。"""
    base = os.path.basename(filename).upper()
    if base.startswith("OR"):
        return "OR"
    if base.startswith("IR"):
        return "IR"
    if base.startswith("B"):
        return "B"
    if base.startswith("N"):
        return "N"
    return "UNKNOWN"


def list_source_files():
    """
    返回筛选后的源域文件列表。

    规则（与论文表 4.2 的样本量完全对应）：
      * 文件名含 "_2" 或 "_3"（即 2、3 马力载荷）；
      * 正常状态 N 的 4 个文件全部保留（无载荷编号）；
      * 文件夹含 "48kHz" → 48 kHz，否则 12 kHz；
      * 文件夹含 "_DE" → 取 DE 通道；含 "_FE" → 取 FE 通道。
    """
    files = []
    for path in sorted(glob.glob(os.path.join(SOURCE_ROOT, "**", "*.mat"), recursive=True)):
        base = os.path.basename(path)
        cls = classify_by_filename(base)
        if cls == "UNKNOWN":
            continue
        if cls != "N" and ("_2" not in base and "_3" not in base):
            continue
        sr = 48000 if "48kHz" in path else 12000
        sensor = "DE" if "_DE" in path else ("FE" if "_FE" in path else "DE")
        files.append(dict(path=path, file=base, label=cls, sr=sr, sensor=sensor))
    return files


def _first_key(mat: dict) -> str:
    for k in mat:
        if not k.startswith("__"):
            return k
    raise KeyError("空 mat 文件")


def load_source_signal(path: str, sensor: str):
    """读取源域 mat 文件，返回 (振动信号, 转速 rpm, 文件编号)。"""
    mat = sio.loadmat(path)
    sig_key = None
    for k in mat:
        if k.startswith("__"):
            continue
        if sig_key is None:
            sig_key = k
        if k.upper().endswith(f"_{sensor}_TIME"):
            sig_key = k
            break
    x = np.asarray(mat[sig_key], dtype=np.float64).ravel()
    # 转速优先读取 mat 中的 RPM 变量；部分文件无该变量，则从文件名解析，最后回退默认值
    rpm_key = next((k for k in mat if "RPM" in k.upper()), None)
    if rpm_key is not None:
        rpm = float(np.asarray(mat[rpm_key]).ravel()[0])
    else:
        import re
        m = re.search(r"\((\d+(?:\.\d+)?)\s*rpm\)", os.path.basename(path), re.IGNORECASE)
        rpm = float(m.group(1)) if m else 1797.0
    return x, rpm, sig_key


def load_target_signal(path: str):
    """读取目标域 mat 文件（单通道 8 s / 32 kHz），返回信号。"""
    mat = sio.loadmat(path)
    x = np.asarray(mat[_first_key(mat)], dtype=np.float64).ravel()
    return x


# ----------------------------------------------------------------------------
# 预处理：重采样 -> 小波去噪 -> 分段 -> Z-score
# ----------------------------------------------------------------------------
def resample_to_target(x: np.ndarray, sr: int) -> np.ndarray:
    """多相抗混叠重采样到 32 kHz（论文 3.3.1 Step2）。"""
    if sr == CFG["TARGET_SR"]:
        return x.copy()
    frac = Fraction(CFG["TARGET_SR"], sr).limit_denominator(1000)
    return signal.resample_poly(x, frac.numerator, frac.denominator)


def wavelet_denoise(x: np.ndarray) -> np.ndarray:
    """sym8 小波分解 + 中位数阈值软阈值去噪（论文 3.3.1 Step3）。"""
    wavelet = CFG["WAVELET"]
    coeffs = pywt.wavedec(x, wavelet, level=CFG["DEC_LEVEL"])
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(len(x)))
    new_coeffs = [coeffs[0]] + [pywt.threshold(c, thr, mode="soft") for c in coeffs[1:]]
    y = pywt.waverec(new_coeffs, wavelet)
    return y[: len(x)]


def segment_signal(x: np.ndarray, win=None, hop=None):
    """滑动窗口分段，返回二维数组 (n_segments, win)。"""
    win = win or CFG["WIN_LENGTH"]
    hop = hop or CFG["HOP_LENGTH"]
    if len(x) < win:
        return np.empty((0, win))
    idx = range(0, len(x) - win + 1, hop)
    seg = np.stack([x[i:i + win] for i in idx])
    return seg


def zscore_segments(seg: np.ndarray) -> np.ndarray:
    """逐段 Z-score 标准化。"""
    mean = seg.mean(axis=1, keepdims=True)
    std = seg.std(axis=1, keepdims=True) + 1e-9
    return (seg - mean) / std


def preprocess_signal(x: np.ndarray, sr: int) -> np.ndarray:
    """
    完整预处理，返回重采样、去噪、分段后的信号矩阵（不做逐段 Z-score）。

    特征提取需要保留真实幅值信息（否则 RMS 恒为 1，频带能量也只反映相对值）；
    后续分类模型统一用 StandardScaler 做标准化。
    """
    x = resample_to_target(np.asarray(x, dtype=np.float64).ravel(), sr)
    x = wavelet_denoise(x)
    return segment_signal(x)


# ----------------------------------------------------------------------------
# 特征提取
# ----------------------------------------------------------------------------
def fault_frequencies(rpm: float, bearing: dict) -> dict:
    """按论文式 (3.14)~(3.16) 计算理论故障特征频率。"""
    fr = rpm / 60.0
    n, d, D = bearing["n"], bearing["d"], bearing["D"]
    ratio = d / D
    return {
        "BPFO": fr * n / 2.0 * (1 - ratio),
        "BPFI": fr * n / 2.0 * (1 + ratio),
        "BSF": fr * D / d * (1 - ratio ** 2),
    }


def envelope_spectrum(segment: np.ndarray, fs=None):
    """带通滤波 -> Hilbert 包络 -> FFT，返回 (频率轴, 包络幅值谱, 包络信号)。"""
    fs = fs or CFG["TARGET_SR"]
    sos = signal.butter(
        CFG["BUTTER_ORDER"], CFG["BANDPASS"], "bandpass", fs=fs, output="sos"
    )
    filtered = signal.sosfilt(sos, segment)
    envelope = np.abs(signal.hilbert(filtered))
    amp = np.abs(np.fft.rfft(envelope))
    freq = np.fft.rfftfreq(len(envelope), d=1.0 / fs)
    return freq, amp, envelope


def band_energy(freq: np.ndarray, amp: np.ndarray, center: float) -> float:
    """
    在中心频率 ±max(3%·f, 2 Hz) 的频带内积分包络能量（幅值平方和）。
    相比取单个 FFT bin，能容忍转速波动、滚动体滑动和频率估计误差。
    """
    half = max(CFG["MIN_BAND_HZ"], CFG["HARMONIC_BAND"] * center)
    mask = (freq >= center - half) & (freq <= center + half)
    if not np.any(mask):
        idx = int(np.argmin(np.abs(freq - center)))
        return float(amp[idx] ** 2)
    return float(np.sum(amp[mask] ** 2))


def wavelet_packet_entropy(segment: np.ndarray) -> float:
    """小波包能量熵（论文式 3.22~3.23）。"""
    wp = pywt.WaveletPacket(
        data=segment, wavelet=CFG["WAVELET"], mode="symmetric", maxlevel=CFG["WPT_LEVEL"]
    )
    nodes = wp.get_level(CFG["WPT_LEVEL"], order="natural")
    energy = np.array([np.sum(node.data ** 2) for node in nodes], dtype=np.float64)
    p = energy / (energy.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def extract_features(segment: np.ndarray, rpm: float, bearing: dict) -> dict:
    """
    提取单个样本段的 19 维特征（升级版）：

    时域 5 个：RMS、峭度、峰值因子、偏度、峰峰值（保留真实幅值，RMS 不再恒为 1）
    包络 1 个：包络峭度（对冲击性故障敏感）
    时频 1 个：小波包能量熵
    频域 12 个：BPFO/BPFI/BSF 的 1~3 次谐波频带能量（log1p 压缩）
                + 三类谐波能量占比（用于机理规则与可解释性）

    频带能量采用 ±3%（最小 ±2 Hz）积分，而不是单个 FFT bin，以容忍转速波动、
    滚动体滑动和理论频率偏差。
    """
    feats = {}
    mu = segment.mean()
    var = segment.var()
    rms = np.sqrt(np.mean(segment ** 2))
    std = np.sqrt(var) + 1e-12

    feats["RMS"] = float(rms)
    feats["Kurtosis"] = float(np.mean((segment - mu) ** 4) / (var ** 2 + 1e-12))
    feats["Crest_Factor"] = float(np.max(np.abs(segment)) / (rms + 1e-12))
    feats["Skewness"] = float(np.mean((segment - mu) ** 3) / (std ** 3 + 1e-12))
    feats["Peak_to_Peak"] = float(segment.max() - segment.min())
    feats["WPE_Entropy"] = wavelet_packet_entropy(segment)

    freqs = fault_frequencies(rpm, bearing)
    freq_axis, amp, envelope = envelope_spectrum(segment)

    env_mu, env_var = envelope.mean(), envelope.var()
    feats["Envelope_Kurtosis"] = float(
        np.mean((envelope - env_mu) ** 4) / (env_var ** 2 + 1e-12))

    raw_energy = {}
    for name in ("BPFO", "BPFI", "BSF"):
        for k in CFG["HARMONICS"]:
            key = f"A_{name}_{k}"
            raw_energy[key] = band_energy(freq_axis, amp, freqs[name] * k)

    total = sum(raw_energy.values()) + 1e-12
    for name in ("BPFO", "BPFI", "BSF"):
        feats[f"R_{name}"] = float(
            sum(raw_energy[f"A_{name}_{k}"] for k in CFG["HARMONICS"]) / total)

    # 频带能量跨越多个数量级，取 log1p 压缩动态范围（占比仍用原始能量计算）
    for key, value in raw_energy.items():
        feats[key] = float(np.log1p(value))
    return feats


def extract_features_legacy(segment: np.ndarray, rpm: float, bearing: dict) -> dict:
    """15 维基线特征：谐波取单个 FFT bin 幅值，不做频带积分与占比。

    仅用于跨轴承迁移诊断，与论文原始流程保持一致，保证问题三的分组结果可复现。
    """
    feats = {}
    mu, var = segment.mean(), segment.var()
    rms = np.sqrt(np.mean(segment ** 2))
    std = np.sqrt(var) + 1e-12

    feats["RMS"] = float(rms)
    feats["Kurtosis"] = float(np.mean((segment - mu) ** 4) / (var ** 2 + 1e-12))
    feats["Crest_Factor"] = float(np.max(np.abs(segment)) / (rms + 1e-12))
    feats["Skewness"] = float(np.mean((segment - mu) ** 3) / (std ** 3 + 1e-12))
    feats["Peak_to_Peak"] = float(segment.max() - segment.min())
    feats["WPE_Entropy"] = wavelet_packet_entropy(segment)

    freqs = fault_frequencies(rpm, bearing)
    freq_axis, amp, _ = envelope_spectrum(segment)
    for name in ("BPFO", "BPFI", "BSF"):
        for k in CFG["HARMONICS"]:
            idx = int(np.argmin(np.abs(freq_axis - freqs[name] * k)))
            feats[f"A_{name}_{k}"] = float(amp[idx])
    return feats


# ----------------------------------------------------------------------------
# 数据集构建
# ----------------------------------------------------------------------------
def build_source_dataset(verbose=True, zscore=False, legacy=False) -> pd.DataFrame:
    """筛选 + 预处理 + 特征提取，构建源域特征数据集。

    zscore=True 时对每个样本段做 Z-score，得到幅值不变特征，供跨域迁移使用。
    legacy=True 时使用 15 维基线特征。
    """
    extract = extract_features_legacy if legacy else extract_features
    records = []
    files = list_source_files()
    if verbose:
        print(f"[源域] 共筛选到 {len(files)} 个文件")
    for i, info in enumerate(files, 1):
        x, rpm, _ = load_source_signal(info["path"], info["sensor"])
        segs = preprocess_signal(x, info["sr"])
        if zscore and len(segs):
            segs = zscore_segments(segs)
        bearing = BEARING[info["sensor"]]
        rel_path = os.path.relpath(info["path"], SOURCE_ROOT)
        for s in segs:
            row = extract(s, rpm, bearing)
            row.update(label=info["label"], source_file=info["file"],
                       source_path=rel_path, sensor=info["sensor"], rpm=rpm)
            records.append(row)
        if verbose and (i % 10 == 0 or i == len(files)):
            print(f"  已处理 {i}/{len(files)} 个文件，累计样本 {len(records)}")
    df = pd.DataFrame(records)
    return df


def build_target_dataset(verbose=True, zscore=False, legacy=False) -> pd.DataFrame:
    """目标域 A~P 预处理 + 特征提取，group 列记录文件字母。"""
    extract = extract_features_legacy if legacy else extract_features
    records = []
    files = sorted(glob.glob(os.path.join(TARGET_ROOT, "*.mat")))
    if verbose:
        print(f"[目标域] 共 {len(files)} 个文件")
    for i, path in enumerate(files, 1):
        group = os.path.splitext(os.path.basename(path))[0]
        x = load_target_signal(path)
        segs = preprocess_signal(x, CFG["TARGET_SR"])
        if zscore and len(segs):
            segs = zscore_segments(segs)
        for s in segs:
            row = extract(s, CFG["TARGET_RPM"], TARGET_BEARING)
            row["group"] = group
            records.append(row)
        if verbose:
            print(f"  {group}: {len(segs)} 个样本段")
    df = pd.DataFrame(records)
    return df


def save_feature_csv(df: pd.DataFrame, first_col: str, filename: str,
                     feature_names=None):
    """按“首列为标签/分组 + 特征”的格式保存，供问题二、三、四直接读取。"""
    names = feature_names or FEATURE_NAMES
    cols = [first_col] + names
    out_path = os.path.join(OUTPUT_DIR, filename)
    df[cols].to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  已保存: {out_path}  shape={df[cols].shape}")
    return out_path


def setup_matplotlib():
    """统一设置中文字体与字号。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    })
    return plt
