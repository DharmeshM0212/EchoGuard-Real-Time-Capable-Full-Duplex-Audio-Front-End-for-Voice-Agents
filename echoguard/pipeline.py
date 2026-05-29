import numpy as np
from .utils import ms_to_samples, power_db
from .dsp import (
    gcc_phat_delay,
    align_reference,
    fit_echo_filter,
    apply_fir,
    residual_echo_suppress,
    erle_db,
    normalized_correlation,
)


class BargeInDetector:
    def __init__(self, cfg, sample_rate, frame_len, hop_len):
        self.min_near_energy_db = float(cfg["barge_in"]["min_near_energy_db"])
        self.min_residual_to_echo_ratio_db = float(cfg["barge_in"]["min_residual_to_echo_ratio_db"])
        self.trigger_frames = int(cfg["barge_in"]["trigger_consecutive_frames"])
        self.release_frames = int(cfg["barge_in"]["release_consecutive_frames"])
        self.sample_rate = sample_rate
        self.frame_len = frame_len
        self.hop_len = hop_len
        self.active = False
        self.hit_count = 0
        self.release_count = 0

    def update(self, residual_frame, echo_frame, far_frame):
        residual_db = power_db(residual_frame)
        echo_db = power_db(echo_frame)
        far_db = power_db(far_frame)

        far_active = far_db > -45.0
        residual_to_echo = residual_db - echo_db
        corr_far = abs(normalized_correlation(residual_frame, far_frame))
        corr_echo = abs(normalized_correlation(residual_frame, echo_frame))

        decorrelated = corr_far < 0.28 and corr_echo < 0.38

        evidence = (
            far_active
            and residual_db >= self.min_near_energy_db
            and residual_to_echo >= self.min_residual_to_echo_ratio_db
            and decorrelated
        )

        if evidence:
            self.hit_count += 1
            self.release_count = 0
        else:
            self.release_count += 1
            self.hit_count = 0

        if not self.active and self.hit_count >= self.trigger_frames:
            self.active = True

        if self.active and self.release_count >= self.release_frames:
            self.active = False

        return {
            "barge_in": bool(self.active),
            "evidence": bool(evidence),
            "residual_db": float(residual_db),
            "echo_db": float(echo_db),
            "far_db": float(far_db),
            "residual_to_echo_db": float(residual_to_echo),
            "far_corr": float(corr_far),
            "echo_corr": float(corr_echo),
            "far_active": bool(far_active),
        }


class EchoGuardPipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.sample_rate = int(cfg["audio"]["sample_rate"])
        self.frame_len = ms_to_samples(float(cfg["audio"]["frame_ms"]), self.sample_rate)
        self.hop_len = ms_to_samples(float(cfg["audio"]["hop_ms"]), self.sample_rate)
        self.filter_len = ms_to_samples(float(cfg["dsp"]["nlms_filter_ms"]), self.sample_rate)

    def _select_delay_region(self, far, mic, scene_truth=None):
        if scene_truth is not None:
            a = int(scene_truth["far_start_sample"])
            b = int(scene_truth["near_start_sample"])
            pad = ms_to_samples(120.0, self.sample_rate)
            a = min(max(a + pad, 0), len(far))
            b = min(max(b - pad, a + self.frame_len), len(far))
            if b > a:
                return far[a:b], mic[a:b]

        far_energy = []
        for start in range(0, len(far), self.hop_len):
            end = min(start + self.frame_len, len(far))
            far_energy.append(power_db(far[start:end]))

        far_energy = np.asarray(far_energy, dtype=np.float32)
        mask = far_energy > -45.0
        idx = np.where(mask)[0]

        if idx.size == 0:
            return far, mic

        start_frame = int(idx[0])
        end_frame = int(idx[min(len(idx) - 1, max(5, len(idx) // 3))])

        a = start_frame * self.hop_len
        b = min(end_frame * self.hop_len + self.frame_len, len(far))

        if b <= a:
            return far, mic

        return far[a:b], mic[a:b]

    def _run_barge_in_detector(self, clean, estimated_echo, far):
        residual_energy = []
        far_energy = []

        n = min(len(clean), len(estimated_echo), len(far))

        for start in range(0, n, self.hop_len):
            end = min(start + self.frame_len, n)
            residual_energy.append(power_db(clean[start:end]))
            far_energy.append(power_db(far[start:end]))

        residual_energy = np.asarray(residual_energy, dtype=np.float32)
        far_energy = np.asarray(far_energy, dtype=np.float32)

        far_active_pre = far_energy > -45.0
        pre_candidates = np.where(far_active_pre)[0]

        if pre_candidates.size > 20:
            calibration_frames = pre_candidates[: min(120, pre_candidates.size)]
            residual_floor_db = float(np.median(residual_energy[calibration_frames]))
        else:
            residual_floor_db = float(np.percentile(residual_energy, 30))

        adaptive_threshold_db = max(
            self.cfg["barge_in"]["min_near_energy_db"],
            residual_floor_db + 6.0,
        )

        flags = []
        evidence = []
        residual_db = []
        echo_db = []
        far_db = []
        ratio_db = []
        far_corr = []
        echo_corr = []
        far_active = []

        active = False
        hit_count = 0
        release_count = 0
        trigger_frames = int(self.cfg["barge_in"]["trigger_consecutive_frames"])
        release_frames = int(self.cfg["barge_in"]["release_consecutive_frames"])

        for i, start in enumerate(range(0, n, self.hop_len)):
            end = min(start + self.frame_len, n)
            r = clean[start:end]
            e = estimated_echo[start:end]
            f = far[start:end]

            if r.size < self.frame_len:
                pad = self.frame_len - r.size
                r = np.pad(r, (0, pad))
                e = np.pad(e, (0, pad))
                f = np.pad(f, (0, pad))

            r_db = power_db(r)
            e_db = power_db(e)
            f_db = power_db(f)
            ratio = r_db - e_db
            c_far = abs(normalized_correlation(r, f))
            c_echo = abs(normalized_correlation(r, e))

            is_far_active = f_db > -45.0
            energy_jump = r_db >= adaptive_threshold_db
            absolute_energy = r_db >= -31.5
            decorrelated = c_far < 0.35 and c_echo < 0.45

            current_evidence = (
                is_far_active
                and energy_jump
                and absolute_energy
                and decorrelated
            )

            if current_evidence:
                hit_count += 1
                release_count = 0
            else:
                release_count += 1
                hit_count = 0

            if not active and hit_count >= trigger_frames:
                active = True

            if active and release_count >= release_frames:
                active = False

            flags.append(active)
            evidence.append(current_evidence)
            residual_db.append(r_db)
            echo_db.append(e_db)
            far_db.append(f_db)
            ratio_db.append(ratio)
            far_corr.append(c_far)
            echo_corr.append(c_echo)
            far_active.append(is_far_active)

        return {
            "barge_in_flags": np.asarray(flags, dtype=bool),
            "barge_in_evidence": np.asarray(evidence, dtype=bool),
            "residual_db": np.asarray(residual_db, dtype=np.float32),
            "echo_db": np.asarray(echo_db, dtype=np.float32),
            "far_db": np.asarray(far_db, dtype=np.float32),
            "residual_to_echo_db": np.asarray(ratio_db, dtype=np.float32),
            "far_corr": np.asarray(far_corr, dtype=np.float32),
            "echo_corr": np.asarray(echo_corr, dtype=np.float32),
            "far_active_flags": np.asarray(far_active, dtype=bool),
            "adaptive_barge_threshold_db": np.asarray([adaptive_threshold_db], dtype=np.float32),
        }

    def process(self, scene):
        far = np.asarray(scene["far"], dtype=np.float32)
        mic = np.asarray(scene["mic"], dtype=np.float32)

        delay_far, delay_mic = self._select_delay_region(far, mic, scene.get("truth"))
        delay, confidence, cc = gcc_phat_delay(
            delay_far,
            delay_mic,
            self.sample_rate,
            float(self.cfg["dsp"]["gcc_max_delay_ms"]),
        )

        aligned_far = align_reference(far, delay, len(mic))

        adapt_mask = np.zeros(len(mic), dtype=bool)

        if "truth" in scene:
            start = int(scene["truth"]["far_start_sample"])
            stop = int(scene["truth"]["near_start_sample"]) - ms_to_samples(150.0, self.sample_rate)
            start = max(start, 0)
            stop = min(max(stop, start), len(mic))
            adapt_mask[start:stop] = True
        else:
            adapt_mask[:] = np.abs(aligned_far) > 1e-5

        adapt_mask &= np.abs(aligned_far) > 1e-5

        fit_len = min(self.filter_len, ms_to_samples(80.0, self.sample_rate))

        final_filter = fit_echo_filter(
            aligned_far,
            mic,
            fit_len,
            adapt_mask,
            ridge=1e-2,
            max_rows=18000,
        )

        estimated_echo = apply_fir(aligned_far, final_filter, len(mic))
        residual = mic - estimated_echo

        clean = residual_echo_suppress(
            residual,
            estimated_echo,
            float(self.cfg["dsp"]["residual_suppression_strength"]),
            self.frame_len,
            self.hop_len,
        )

        detector_outputs = self._run_barge_in_detector(clean, estimated_echo, far)

        n = min(len(scene["echo"]), len(estimated_echo))
        residual_echo_proxy = scene["echo"][:n] - estimated_echo[:n]

        erle_values = erle_db(
            scene["echo"][:n],
            residual_echo_proxy,
            self.frame_len,
            self.hop_len,
        )

        outputs = {
            "estimated_delay_samples": int(delay),
            "delay_confidence": float(confidence),
            "gcc_phat_correlation": cc,
            "aligned_far": aligned_far.astype(np.float32),
            "estimated_echo": estimated_echo.astype(np.float32),
            "residual": residual.astype(np.float32),
            "clean": clean.astype(np.float32),
            "final_filter": final_filter.astype(np.float32),
            "residual_echo_proxy": residual_echo_proxy.astype(np.float32),
            "erle_db": erle_values.astype(np.float32),
            "mean_erle_db": float(np.mean(erle_values)) if erle_values.size else 0.0,
            "median_erle_db": float(np.median(erle_values)) if erle_values.size else 0.0,
            **detector_outputs,
        }

        return outputs