"""Image-processing stages available to the adaptive pipeline.

Stateless stages are plain `image -> image` callables; stateful
stages (e.g. TemporalAverage) are classes registered as factories
in PIPELINE_REGISTRY so each resolve_pipeline call yields a fresh
instance and state cannot leak between runs in the same interpreter.

Inputs are 2-D grayscale or 3-D BGR uint8 arrays; stages do not
mutate the input in place (OpenCV honors this for the defaults
used here, and the Pipeline runner also copies intermediates so
callers may retain per-stage references).

Operation count model (ops_count):

Each stage exposes

    ops_count(image_shape: tuple[int, ...]) -> int

estimating the number of scalar arithmetic / compare / memory
operations one call performs on an image of image_shape. This is the
abstract work, not a machine-specific cycle count: no SIMD, cache, or
thread adjustments. The value is useful as a hardware-independent
cost metric alongside wall-time measurements because ops/frame is
reproducible across dev host and target platform, while cpu_ms is not.

Per-stage formulas, with N = H*W the number of pixels:

    gaussian_denoise     2 * ksize * N
                         (separable conv, ksize MACs per pass x 2)

    median_denoise       ksize^2 * N
                         (upper bound; histogram-update median keeps
                          per-pixel cost constant-ish for small ksize)

    bilateral_denoise    4 * d^2 * N
                         (d^2 neighbors, ~4 ops each: diff,
                          range-kernel eval, multiply, accumulate)

    nl_means_denoise     srch^2 * tmpl^2 * N
                         (upper bound; OpenCV fastNl amortizes part of
                          this with integral images)

    gamma_correction     N
                         (one LUT lookup + one store per pixel)

    histogram_equalize   2 * N + 256
                         (build histogram pass + remap pass, plus 256
                          CDF entries)

    clahe                8 * N + 512 * prod(tile_size)
                         (bilinear interp ~8 ops/pixel + per-tile
                          histogram/clip/CDF ~512 ops)

    single_scale_retinex 2 * (ceil(6*sigma) + 1) * N + 11 * N
                         (Gaussian blur dominates; 11N tail covers
                          cast+add, 2 logs, subtract, minmax, affine,
                          clip+cast)

    temporal_average     5 * N
                         (accumulateWeighted 2N + clip 2N + cast N;
                          first-call seed path is biased low at N)

    anscombe_forward     5 * N
                         (cast to float, affine scale + offset, sqrt,
                          outer multiply)

    anscombe_inverse     7 * N
                         (square, affine, clip, cast back to uint8)

    bm3d_denoise         2 * srch^2 * tmpl^2 / step^2 * N
                         (two passes, per-reference-patch block match
                          plus 3D transform; step is the stride between
                          reference patches)

    bm3d_vst_denoise     sum of anscombe_forward + bm3d_denoise
                         + anscombe_inverse (the VST sandwich)
"""

import cv2
import numpy as np
import pywt
import bm3d

def _n_pixels(image_shape: tuple[int, ...]) -> int:
    """
    Number of pixels N in a 2-D or 3-D image shape, i.e. H*W.

    Channel depth is not counted as pixels; stages that operate
    per-channel account for that inside their own ops_count formula
    (e.g. a 3-channel stage would multiply by 3 itself).
    """
    return int(image_shape[0] * image_shape[1])


# ---------------------------------------------------------------------
# Sensor calibration
# ---------------------------------------------------------------------


def black_level_subtract(image: np.ndarray,
                         black_level: int = 12) -> np.ndarray:
    """
    Subtract a constant pedestal from every pixel and clip at zero.

    CMOS sensors usually offset their raw output by a small black
    level so readout noise stays positive; subtracting it back gives
    the Anscombe transforms downstream the zero-mean signal they were
    characterized against. A single scalar stands in for the per-pixel
    dark frame a calibrated camera would carry; default 12 is a
    plausible 8-bit value, a real deployment would set it from a
    covered-lens capture.
    """
    if np.issubdtype(image.dtype, np.integer):
        out = image.astype(np.int16) - int(black_level)
        return np.clip(out, 0, 255).astype(image.dtype)
    return np.clip(image - black_level, 0.0, None)


# One subtract + one clip + one cast per pixel.
black_level_subtract.ops_count = (
    lambda shape, black_level=12: 3 * _n_pixels(shape))


# ---------------------------------------------------------------------
# Denoisers - rough cost ordering: gaussian < median < bilateral < nlm
# ---------------------------------------------------------------------


def gaussian_denoise(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    """
    Plain Gaussian blur of width ksize (pixels).

    Cheap per pixel but blurs landmark edges along with the noise. For
    an image I the output is the convolution

        I_out(x, y) = sum_{i, j} G(i, j; sigma) * I(x - i, y - j)

    where G is a normalized 2-D Gaussian. OpenCV's GaussianBlur with
    sigma = 0 picks sigma implicitly as 0.3*((ksize-1)*0.5 - 1) + 0.8
    and performs the convolution separably (row pass followed by
    column pass), which is why the ops_count is 2 * ksize * N rather
    than ksize^2 * N.
    """
    return cv2.GaussianBlur(image, (ksize, ksize), 0)


# 2 passes (row, column) x ksize MACs per pass = 2 * ksize ops/pixel.
gaussian_denoise.ops_count = (
    lambda shape, ksize=5: 2 * ksize * _n_pixels(shape))


def median_denoise(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    """
    Median filter over a ksize x ksize neighborhood.

    Each output pixel is the median of its ksize^2 neighbors:

        I_out(x, y) = median{I(x + i, y + j) : |i|, |j| <= ksize // 2}

    Edge-preserving and especially effective against salt-and-pepper
    or outlier pixels; cost scales poorly with ksize. OpenCV's
    medianBlur uses a histogram-update algorithm for small ksize that
    keeps per-pixel cost near constant for uint8 input.
    """
    return cv2.medianBlur(image, ksize)


# Upper bound: ksize^2 compares per pixel. Huang-style histogram
# update keeps this roughly constant across ksize in practice for
# uint8 input, but we report the naive bound.
median_denoise.ops_count = (
    lambda shape, ksize=5: ksize * ksize * _n_pixels(shape))


def bilateral_denoise(image: np.ndarray, d: int = 5,
                      sigma_color: float = 50.0,
                      sigma_space: float = 50.0) -> np.ndarray:
    """
    Bilateral filter over a d x d neighborhood.

    Edge-preserving denoise; each output pixel is a weighted average
    of its neighbors with two separable kernels, one on spatial
    distance and one on intensity difference:

        I_out(p) = (1 / W(p)) * sum_q I(q)
                  * G_space(||p - q||; sigma_space)
                  * G_color(|I(p) - I(q)|; sigma_color)

        W(p)    = sum_q G_space * G_color

    where G_* are un-normalized Gaussians. The intensity kernel
    suppresses averaging across strong edges (different I(p), I(q)),
    giving the edge-preserving behavior. Typical cost is ~3-5x
    Gaussian blur at the same kernel width.
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


# Per pixel: d^2 neighbors, each a (diff, range-kernel eval,
# multiply, accumulate) = ~4 ops.
bilateral_denoise.ops_count = (
    lambda shape, d=5: 4 * d * d * _n_pixels(shape))


def guided_filter(image: np.ndarray, radius: int = 4, eps: float = 1e-2) -> np.ndarray:
    """
    Guided filter (He et al. 2010) with the image used as its own guide.

    Edge-preserving denoise that runs in O(N) regardless of radius -
    each step is a box-mean reducible to integral images. For a guide G
    and input I (here both equal to image) the output at p is the
    spatially-varying linear model

        a(p) = (mean(G*I) - mean(G)*mean(I))
             / (var(G) + eps)
        b(p) = mean(I) - a(p) * mean(G)
        I_out(p) = mean(a)*G(p) + mean(b)

    with all means taken over a box of side 2*radius+1. eps controls the
    edge sensitivity: larger eps degenerates toward a plain box blur,
    smaller preserves more structure but tolerates less noise. Typical
    cost is comparable to bilateral at small radius and significantly
    cheaper at large radius because it does not scale with the spatial
    kernel.

    Implemented from primitives because cv2.ximgproc.guidedFilter ships
    only with opencv-contrib, which is not in this project's
    requirements.
    """
    if image.ndim == 3:
        out = np.empty_like(image)
        for c in range(image.shape[2]):
            out[..., c] = guided_filter(image[..., c], radius, eps)
        return out
    img_f = image.astype(np.float32) / 255.0
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(img_f, -1, ksize)
    mean_ii = cv2.boxFilter(img_f * img_f, -1, ksize)
    var_i = mean_ii - mean_i * mean_i
    a = var_i / (var_i + eps)
    b = mean_i - a * mean_i
    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    out = mean_a * img_f + mean_b
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


# Per pixel: 4 box filters (each O(1) per pixel via integral images,
# ~6 ops) + ~10 ops of pointwise arithmetic = ~34 ops/pixel,
# independent of radius.
guided_filter.ops_count = (
    lambda shape, radius=4, eps=1e-2: 34 * _n_pixels(shape))


def wavelet_denoise(image: np.ndarray, wavelet: str = "db2",
                    level: int = 2, sigma: float | None = None) -> np.ndarray:
    """
    Wavelet soft-threshold denoise with a BayesShrink-style threshold.

    Decomposes the image with a 2-D discrete wavelet transform into a
    coarse approximation plus high-frequency detail bands at multiple
    scales, soft-thresholds the detail coefficients, and reconstructs.
    Threshold per band b uses BayesShrink (Chang et al. 2000):

        sigma_n   = MAD(HH band at level 1) / 0.6745
        sigma_b   = sqrt(max(var(b) - sigma_n^2, 1e-6))
        T_b       = sigma_n^2 / sigma_b

    where HH is the diagonal-detail band of the finest scale (a robust
    noise-variance estimator). Soft thresholding is

        eta(c, T) = sign(c) * max(|c| - T, 0)

    Cost sits in the gap between bilateral and NLM and is dominated by
    the wavelet transform itself (~O(N) per level).

    Returns a uint8 image when the input is integer-valued and a
    float32 image when the input is floating-point. The float branch
    matters for the GAT-stabilized domain (anscombe_forward output is
    in roughly [0.9, 7.2], well below 255), where unconditional
    casting back to uint8 would destroy almost all signal.

    Raises:
        ImportError: if pywavelets is not installed.
    """
    img_f = image.astype(np.float32)
    coeffs = pywt.wavedec2(img_f, wavelet=wavelet, level=level)
    # Robust noise estimate from the finest-scale diagonal band.
    fine_hh = coeffs[-1][2]
    if sigma is None:
        sig = float(np.median(np.abs(fine_hh)) / 0.6745 + 1e-6)
    else:
        sig = float(sigma)
    new_coeffs = [coeffs[0]]
    for detail in coeffs[1:]:
        thresh_band = []
        for band in detail:
            band_var = float(np.var(band))
            sig_b = np.sqrt(max(band_var - sig * sig, 1e-6))
            t = (sig * sig) / sig_b
            thresh_band.append(pywt.threshold(band, t, mode="soft"))
        new_coeffs.append(tuple(thresh_band))
    out = pywt.waverec2(new_coeffs, wavelet=wavelet)
    out = np.asarray(out[:image.shape[0], :image.shape[1]],
                     dtype=np.float32)
    if np.issubdtype(image.dtype, np.floating):
        return out
    return np.clip(out, 0, 255).astype(np.uint8)


# Forward + inverse DWT each ~8 ops/pixel per level (4-tap db2-style
# kernel, separable); thresholding scans every detail coefficient
# (~3N total across levels). Empirical multiplier ~25 ops/pixel/level.
wavelet_denoise.ops_count = (
    lambda shape, wavelet="db2", level=2, sigma=None:
        25 * level * _n_pixels(shape))


def nl_means_denoise(image: np.ndarray, h: float = 10.0,
                     template_window: int = 7, search_window: int = 21) -> np.ndarray:
    """
    Non-local means denoising.

    Best-in-class for Gaussian noise; slow. For each output pixel p
    the filter compares the template_window-sized patch around p
    against every candidate patch in a search_window-sized
    neighborhood, and takes a weighted average of the *center*
    pixels of each candidate patch:

        I_out(p) = (1 / Z(p))
                   * sum_q exp(-||P(p) - P(q)||^2 / h^2) * I(q)

        Z(p)     = sum_q exp(-||P(p) - P(q)||^2 / h^2)

    where P(x) is the template patch centered at x and ||.|| is sum of
    squared differences. Typically 10-50x the cost of bilateral.
    Automatically uses the color variant for 3-channel inputs.
    """
    if image.ndim == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, h, h,
                                               template_window, search_window)
    return cv2.fastNlMeansDenoising(image, None, h,
                                    template_window, search_window)


# Per pixel: search_window^2 candidate patches, each a
# template_window^2 SSD. OpenCV's fastNl variant amortizes part of
# this across the image via integral images, so this is an upper bound.
nl_means_denoise.ops_count = (
    lambda shape, tmpl=7, srch=21:
        (srch * srch) * (tmpl * tmpl) * _n_pixels(shape))


# ---------------------------------------------------------------------
# Contrast / tone-mapping
# ---------------------------------------------------------------------


def clahe(image: np.ndarray, clip_limit: float = 2.0,
          tile_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Contrast-Limited Adaptive Histogram Equalization (CLAHE).

    The image is partitioned into tile_size tiles. Inside each tile a
    256-bin histogram h is built, clipped so no bin exceeds
    clip_limit * mean(h) (excess mass redistributed uniformly), and
    turned into a per-tile mapping

        T_tile(i) = round(255 * cdf_clipped(i))

    Output pixels use the mapping for their tile and neighbors; to
    avoid tile-boundary seams, values are bi-linearly interpolated
    between the four nearest tile mappings. Applied to the luminance
    channel only for color input (LAB space), so chroma is
    preserved.
    """
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    if image.ndim == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = op.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return op.apply(image)


# Per-tile work: histogram build (tile_px ops) + clip (256) + CDF
# (256) ~= tile_px + 512. Summing across tiles gives tile work
# ~= N + 512*tiles. Per output pixel: bilinear interpolation between
# 4 tile LUTs = ~8 ops. Total ~= 8N + 512 * prod(tile_size).
clahe.ops_count = (
    lambda shape, tile=(8, 8):
        8 * _n_pixels(shape) + 512 * tile[0] * tile[1])


def histogram_equalize(image: np.ndarray) -> np.ndarray:
    """
    Plain global histogram equalization.

    Builds a single 256-bin histogram h over the whole image and
    remaps each pixel through the cumulative distribution:

        T(i) = round(255 * cdf(i))
        cdf(i) = sum_{j <= i} h(j) / N

    Cheaper than CLAHE and more aggressive: with no tile-level clip
    limit this can over-amplify noise in dark regions. For color
    input the luminance channel is equalized in YUV space so chroma
    is not distorted.
    """
    if image.ndim == 3:
        yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
    return cv2.equalizeHist(image)


# 1 pass to build histogram + 1 pass to remap through CDF = 2N. CDF
# construction itself walks 256 bins.
histogram_equalize.ops_count = (
    lambda shape: 2 * _n_pixels(shape) + 256)


def gamma_correction(image: np.ndarray, gamma: float = 1.8) -> np.ndarray:
    """
    Non-linear brightness stretch applied via LUT.

    Each input intensity i in [0, 255] is remapped as

        T(i) = round(255 * (i / 255) ** (1 / gamma))

    with gamma > 1 brightening shadows (useful in low-light imagery)
    and gamma < 1 crushing them. Implemented as a single cv2.LUT
    lookup, so runtime cost is effectively one memory pass over the
    image.
    """
    inv = 1.0 / gamma
    table = (
        (np.arange(256, dtype=np.float64) / 255.0) ** inv * 255.0
    ).astype(np.uint8)
    return cv2.LUT(image, table)


# One LUT lookup + one store per pixel.
gamma_correction.ops_count = lambda shape: _n_pixels(shape)


def single_scale_retinex(image: np.ndarray, sigma: float = 30.0) -> np.ndarray:
    """
    Single-scale retinex (SSR) illumination normalization.

    The image is interpreted as I = R * L (reflectance times
    illumination). Assuming the illumination L is spatially smooth,
    SSR estimates log R by subtracting a log of a Gaussian blur of
    the input:

        R(x, y) ~ exp( log(I(x, y) + 1) - log(G_sigma * I + 1) )

    (the +1 is a small epsilon to avoid log(0)). The log-ratio is
    then linearly stretched to [0, 255] via min-max scaling and
    clipped back to uint8. When the log-ratio is nearly uniform
    (hi - lo < 1e-3) the min-max stretch would amplify
    floating-point noise into fabricated structure, so the input is
    returned unchanged in that case.
    """
    img_f = image.astype(np.float32) + 1.0
    blur = cv2.GaussianBlur(img_f, (0, 0), sigma)
    ssr = np.log(img_f) - np.log(blur + 1.0)

    # If the log-ratio is nearly uniform (e.g., the input is flat),
    # NORM_MINMAX would stretch floating-point noise across the full
    # [0, 255] range and fabricate structure. Fall back to the
    # original image in that case.
    lo, hi = float(ssr.min()), float(ssr.max())
    if hi - lo < 1e-3:
        return image

    ssr = (ssr - lo) * (255.0 / (hi - lo))
    return np.clip(ssr, 0, 255).astype(np.uint8)


def _retinex_ops(shape, sigma=30.0):
    """
    Analytical op count for single_scale_retinex at the given image
    shape and sigma.

    Broken out as a named function (rather than a lambda) because the
    Gaussian kernel size depends on sigma in a way that is clearer as
    a statement than an inline expression. OpenCV's GaussianBlur with
    ksize = (0, 0) derives ksize as ceil(6*sigma) + 1; separable
    convolution then contributes 2 * ksize ops per pixel. The
    log-subtract-normalize-cast tail adds roughly 11 ops per pixel:

        ops = 2 * ksize * N + 11 * N

    Tail breakdown: cast + add (2N), 2 logs (2N), subtract (N),
    minmax (2N), affine scale (2N), clip + cast (2N) = 11N.
    """
    ksize = int(np.ceil(6 * sigma)) + 1
    n = _n_pixels(shape)
    return 2 * ksize * n + 11 * n


single_scale_retinex.ops_count = _retinex_ops


def multi_scale_retinex(image: np.ndarray, 
                        sigmas: tuple[float, ...] = (15.0, 80.0, 250.0)) -> np.ndarray:
    """
    Multi-scale retinex (MSR) - average of single-scale retinex outputs
    at multiple smoothing sigmas.

    Same model as single_scale_retinex but accumulates the log-ratio
    across multiple scales before the linear stretch:

        R(x, y) = (1 / K) * sum_k [ log(I + 1) - log(G_{sigma_k} * I + 1) ]

    where K = len(sigmas). The default scales (15, 80, 250) are the
    canonical Jobson, Rahman & Woodell (1997) values - small sigma
    captures fine detail, large sigma normalizes broad illumination.

    Same flat-image guard as the single-scale form: if the log-ratio
    range is below a small floor, return the input unchanged so the
    min-max stretch does not synthesize structure from float noise.
    """
    img_f = image.astype(np.float32) + 1.0
    log_i = np.log(img_f)
    accum = np.zeros_like(img_f)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(img_f, (0, 0), sigma)
        accum += log_i - np.log(blur + 1.0)
    accum /= float(len(sigmas))

    lo, hi = float(accum.min()), float(accum.max())
    if hi - lo < 1e-3:
        return image
    accum = (accum - lo) * (255.0 / (hi - lo))
    return np.clip(accum, 0, 255).astype(np.uint8)


def _msr_ops(shape, sigmas=(15.0, 80.0, 250.0)):
    """
    Op count for multi-scale retinex: one Gaussian blur per scale plus
    a shared log-subtract-normalize tail (~12 ops/pixel).
    """
    n = _n_pixels(shape)
    blur_ops = sum(2 * (int(np.ceil(6 * s)) + 1) * n for s in sigmas)
    return blur_ops + 12 * n


multi_scale_retinex.ops_count = _msr_ops


# ---------------------------------------------------------------------
# Blob prefilters - cheap stages that enhance circular landmarks
# ahead of SimpleBlobDetector. Both are matched filters for radially
# symmetric bright spots on a darker background, so their output goes
# almost directly into the detector with minimal disk reshaping.
# ---------------------------------------------------------------------


def top_hat(image: np.ndarray, ksize: int = 9) -> np.ndarray:
    """
    White top-hat morphological filter.

    Subtracts a morphological opening from the input:

        I_out = I - open(I, B)
        open(I, B) = dilate(erode(I, B), B)

    where B is a circular structuring element of side ksize. The
    opening keeps the dim background and suppresses bright spots
    smaller than B; subtracting it isolates exactly those spots, so
    landmark disks pop out and the slowly-varying floor + obstacles go
    to ~0. Output is uint8 in [0, 255]. ksize should be a few pixels
    larger than the landmark core radius so the disks are erased
    cleanly by the opening.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (ksize, ksize))
    return cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)


# Erode + dilate (~2 * ksize^2 compares per pixel) + final subtract.
top_hat.ops_count = (
    lambda shape, ksize=9: (2 * ksize * ksize + 1) * _n_pixels(shape))


def dog_filter(image: np.ndarray,
               sigma_small: float = 1.0,
               sigma_large: float = 3.0) -> np.ndarray:
    """
    Difference-of-Gaussians blob prefilter.

        I_out = clip(G_{sigma_small} * I - G_{sigma_large} * I, 0, 255)

    Approximates a scale-normalized Laplacian-of-Gaussian; the
    difference peaks at blobs whose radius is between the two sigmas.
    The negative half of the response is clipped because
    SimpleBlobDetector is configured for bright-on-dark blobs only.
    The result is rescaled into [0, 255] when the response is
    non-trivial; flat regions short-circuit to the input to avoid
    fabricating contrast from rounding noise.
    """
    img_f = image.astype(np.float32)
    small = cv2.GaussianBlur(img_f, (0, 0), sigma_small)
    large = cv2.GaussianBlur(img_f, (0, 0), sigma_large)
    diff = small - large
    hi = float(diff.max())
    if hi < 1e-3:
        return image
    out = np.clip(diff * (255.0 / hi), 0, 255)
    return out.astype(np.uint8)


def _dog_ops(shape, sigma_small=1.0, sigma_large=3.0):
    """
    Op count for two separable Gaussian blurs plus a subtract + rescale
    + clip tail (~6 ops/pixel).
    """
    n = _n_pixels(shape)
    k_small = 2 * (int(np.ceil(6 * sigma_small)) + 1) * n
    k_large = 2 * (int(np.ceil(6 * sigma_large)) + 1) * n
    return k_small + k_large + 6 * n


dog_filter.ops_count = _dog_ops


# ---------------------------------------------------------------------
# Variance-stabilizing transform (Anscombe / generalized Anscombe)
# ---------------------------------------------------------------------
#
# The sensor noise is signal-dependent (Foi Poisson-Gaussian),
# which makes Gaussian-noise denoisers (BM3D, NLM, bilateral)
# suboptimal on raw pixels. The generalized Anscombe transform
# (GAT) maps the image to a domain with ~unit-variance Gaussian
# noise; the inverse brings the denoised image back.
#
# GAT forward (Starck-Murtagh-Bijaoui form):
#
#     f(p) = (2/a) * sqrt(a*p + (3/8)*a^2 + b)
#
# Algebraic inverse (used here):
#
#     p = (a/4) * f^2 - (3/8)*a - b/a
#
# The algebraic inverse is biased at low intensities; Makitalo & Foi
# (2013) give an exact unbiased inverse via a tabulated correction.
# For a demo at SNR ~ 2-5 the algebraic form is adequate.


def anscombe_forward(image: np.ndarray, noise_a: float = 20.0, noise_b: float = 10.0) -> np.ndarray:
    """Generalized Anscombe transform (GAT) for Foi noise.

    Maps to a float32 image with ~unit-variance Gaussian noise:

        f(p) = (2 / a) * sqrt(a*p + (3/8) * a^2 + b)

    The result is no longer in [0, 255]; the only supported next step
    is a Gaussian-noise denoiser followed by anscombe_inverse.

    noise_a and noise_b must match the sensor's noise model.

    Raises:
        ValueError: if noise_a <= 0 (GAT undefined; use a plain
            Anscombe for pure Poisson data).
    """
    if noise_a <= 0.0:
        raise ValueError(
            f"anscombe_forward requires noise_a > 0, got {noise_a}")
    img_f = image.astype(np.float32)
    arg = noise_a * img_f + (3.0 / 8.0) * noise_a * noise_a + noise_b
    return (2.0 / noise_a) * np.sqrt(np.maximum(arg, 0.0))


# Per pixel: cast (1) + multiply (1) + add (1) + sqrt (1) + multiply
# by 2/a (1) ~= 5 ops.
anscombe_forward.ops_count = (
    lambda shape, noise_a=20.0, noise_b=10.0: 5 * _n_pixels(shape))


def anscombe_inverse(image: np.ndarray, noise_a: float = 20.0, noise_b: float = 10.0) -> np.ndarray:
    """
    Algebraic inverse of the generalized Anscombe transform.

    Given a float32 image f that has been GAT-forwarded (with the
    same noise_a, noise_b) and then denoised in the stabilized
    domain, recover an approximately clean uint8 image:

        p = (a / 4) * f^2 - (3/8) * a - b / a

    The result is clipped to [0, 255] and cast back to uint8 so
    downstream stages (CLAHE, blob detection) see the same dtype
    they saw before the VST sandwich.

    Limitations:

    * The algebraic inverse is biased at low signal - it
      underestimates true intensity when noise_a is large relative
      to the signal. Makitalo & Foi (2013) give an exact unbiased
      inverse via a tabulated correction; adopt that form if the
      low-intensity bias materially affects blob detection.
    * noise_a and noise_b must match the values passed to
      anscombe_forward. Mismatched parameters produce a
      deterministic affine distortion rather than an obvious error.

    Raises:
        ValueError: if noise_a <= 0 (same constraint as the forward
            transform).
    """
    if noise_a <= 0.0:
        raise ValueError(
            f"anscombe_inverse requires noise_a > 0, got {noise_a}")
    img_f = image.astype(np.float32)
    p = (noise_a / 4.0) * img_f * img_f - (3.0 / 8.0) * noise_a \
        - noise_b / noise_a
    return np.clip(p, 0.0, 255.0).astype(np.uint8)


# Per pixel: cast (1) + square (1) + multiply (1) + subtract (2)
# + clip (1) + cast back (1) ~= 7 ops.
anscombe_inverse.ops_count = (
    lambda shape, noise_a=20.0, noise_b=10.0: 7 * _n_pixels(shape))


# ---------------------------------------------------------------------
# BM3D: block-matching and 3D collaborative filtering
# ---------------------------------------------------------------------
#
# BM3D (Dabov et al. 2007) is a patch-based denoiser built around
# two ideas:
#
#   1. Grouping: for each reference patch in the noisy image, find
#      similar patches within a search window and stack them into a
#      3-D array.
#   2. Collaborative filtering: apply a decorrelating 3-D transform
#      (typically DCT + Haar along the stack axis), shrink the
#      coefficients (hard threshold on pass 1, Wiener on pass 2),
#      invert the transform, and scatter overlapping reconstructions
#      back to the image with weighted averaging.
#
# BM3D assumes homoscedastic Gaussian noise, so on the Foi
# Poissonian-Gaussian model the standard pattern is to apply the
# generalized Anscombe transform first (noise -> unit variance),
# then BM3D with sigma_psd = 1, then the inverse GAT. That sandwich
# is bm3d_vst_denoise below; bm3d_denoise is exposed separately for
# users who have their own stabilization story.


def bm3d_denoise(image: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """
    BM3D denoising under the homoscedastic-Gaussian assumption.

    sigma is the standard deviation of the Gaussian noise in the
    input's intensity units. When sigma is omitted, the function
    picks a dtype-based default that matches the two ways the stage is
    used in this project:

        uint8 input   -> sigma = 25.0   (raw-ish image heuristic)
        float input   -> sigma = 1.0    (GAT-stabilized domain)

    The float-input default is what makes the explicit
    anscombe_forward -> bm3d_denoise -> anscombe_inverse stack valid
    through the zero-argument pipeline registry: anscombe_forward
    outputs float32, so the BM3D stage automatically switches to the
    unit-variance sigma the stabilized domain expects.

    Returns a uint8 image when the input is integer-valued and a
    float32 image when the input is floating-point. This matters for
    the VST sandwich: anscombe_forward produces a floating-point
    stabilized-domain image whose amplitudes must *not* be clipped
    back to [0, 255] before anscombe_inverse runs.

    Grayscale only - the project's sensor renders grayscale;
    extending to color would require routing the color API of the
    bm3d package.

    Raises:
        ImportError: if the bm3d package is not installed. BM3D is
            expensive and not always needed, so the import is
            deferred to call time rather than at module import.
    """
    img_f = image.astype(np.float32)
    if sigma is None:
        sigma = 1.0 if np.issubdtype(image.dtype, np.floating) else 25.0
    out = bm3d.bm3d(img_f, sigma_psd=float(sigma))
    out_f = np.asarray(out, dtype=np.float32)
    if np.issubdtype(image.dtype, np.floating):
        return out_f
    return np.clip(out_f, 0.0, 255.0).astype(np.uint8)


def _bm3d_ops(shape, sigma=25.0, search_win=39, tmpl=8, step=3):
    """
    Coarse op-count estimate for one BM3D call.

    BM3D runs two passes (hard-threshold then Wiener). Each pass
    processes one reference patch per step*step-pixel block; for
    each reference it scans a search_win*search_win neighborhood of
    candidate patches, scoring tmpl*tmpl SSD per candidate. The 3-D
    transform + shrinkage + scatter adds a smaller constant per
    reference that we fold into the block-match figure:

        ops ~= 2 * (search_win^2 * tmpl^2 / step^2) * N

    With the default (search_win=39, tmpl=8, step=3) this is
    ~22000 * N, consistent with BM3D running 2-10x NLM's cost on
    typical images. The estimate is coarse on purpose: the bm3d
    package auto-tunes block size and Wiener parameters internally,
    so a sharper formula would not track the actual cost any
    better.
    """
    n = _n_pixels(shape)
    per_ref = search_win * search_win * tmpl * tmpl
    refs_per_pixel = 1.0 / (step * step)
    return int(2 * per_ref * refs_per_pixel * n)


bm3d_denoise.ops_count = _bm3d_ops


def bm3d_vst_denoise(image: np.ndarray, noise_a: float = 20.0, noise_b: float = 10.0) -> np.ndarray:
    """
    VST sandwich: generalized Anscombe -> BM3D -> inverse Anscombe.

    This is the classically correct way to apply BM3D (which
    assumes homoscedastic Gaussian noise) to the Foi
    Poissonian-Gaussian sensor model used here. The GAT stabilizes
    the noise to ~unit variance, BM3D denoises with sigma_psd = 1,
    and the inverse GAT returns a uint8 image in the original
    intensity range.

    noise_a and noise_b should match the sensor's noise model;
    defaults correspond to the low end of the demo noise schedule.
    When the sensor uses a time-varying noise_a_schedule, this
    stage will under- or over-stabilize in regimes far from the
    configured defaults, which shows up as residual signal-dependent
    noise the BM3D step cannot fully remove. That is acceptable for
    a demo but worth flagging for quantitative comparisons.

    Raises:
        ImportError: if the bm3d package is not installed.
        ValueError: if noise_a <= 0 (propagated from
            anscombe_forward).
    """
    stabilized = anscombe_forward(image, noise_a=noise_a, noise_b=noise_b)
    # In the GAT-stabilized domain the noise is approximately
    # unit-variance Gaussian regardless of the intensity, so
    # sigma_psd = 1.0 is the correct choice here; passing the
    # sensor's raw sigma would badly over-denoise.
    denoised = bm3d_denoise(stabilized, sigma=1.0)
    return anscombe_inverse(denoised, noise_a=noise_a, noise_b=noise_b)


def _bm3d_vst_ops(shape, noise_a=20.0, noise_b=10.0):
    """
    Op count for the GAT -> BM3D -> inverse-GAT sandwich.

    Sum of the three component stages at the default BM3D
    parameters. Dominated by bm3d_denoise; the GAT halves
    contribute roughly 12 * N combined, well under 1 percent of
    the BM3D cost in typical configurations.
    """
    return (anscombe_forward.ops_count(shape)
            + bm3d_denoise.ops_count(shape)
            + anscombe_inverse.ops_count(shape))


bm3d_vst_denoise.ops_count = _bm3d_vst_ops


def wavelet_vst_denoise(image: np.ndarray, noise_a: float = 20.0, noise_b: float = 10.0,
                        wavelet: str = "db2", level: int = 2) -> np.ndarray:
    """
    VST sandwich: generalized Anscombe -> wavelet -> inverse Anscombe.

    Same idea as bm3d_vst_denoise but with the cheaper wavelet/
    BayesShrink core in the middle. The GAT stabilizes the
    Poissonian-Gaussian sensor noise to ~unit variance, BayesShrink
    estimates and shrinks it, and the inverse GAT returns a uint8
    image in the original intensity range. Bundled into one stage so
    intermediate level boundaries in the adaptive policy never expose
    the float-typed stabilized-domain image to the blob detector
    (which only accepts uint8).

    BayesShrink already estimates its own noise floor, so the GAT
    sandwich is not strictly required for correctness here - but at
    high noise_a it materially improves the estimator because the
    fine-scale HH band variance is then dominated by the *stabilized*
    noise rather than by signal-dependent variance.

    Raises:
        ImportError: if pywavelets is not installed.
        ValueError: if noise_a <= 0 (propagated from
            anscombe_forward).
    """
    stabilized = anscombe_forward(image, noise_a=noise_a, noise_b=noise_b)
    denoised = wavelet_denoise(stabilized, wavelet=wavelet, level=level)
    return anscombe_inverse(denoised, noise_a=noise_a, noise_b=noise_b)


def _wavelet_vst_ops(shape, noise_a=20.0, noise_b=10.0, wavelet="db2", level=2):
    """
    Op count for the GAT -> wavelet -> inverse-GAT sandwich.

    Sum of the three component stages. Dominated by wavelet_denoise;
    the GAT halves contribute ~12 ops/pixel combined, a small
    fraction of the wavelet cost.
    """
    return (anscombe_forward.ops_count(shape)
            + wavelet_denoise.ops_count(shape, wavelet=wavelet, level=level)
            + anscombe_inverse.ops_count(shape))


wavelet_vst_denoise.ops_count = _wavelet_vst_ops


class _NoiseAdaptiveStage:
    """
    Mixin for stages whose behavior depends on the sensor noise model.

    AdaptivePolicy pushes the camera's live (noise_a, noise_b) values
    into these stages before each pipeline run so experiments with a
    noise_a schedule use the correct transform parameters rather than a
    stale compile-time default.
    """

    def __init__(self, noise_a: float = 20.0, noise_b: float = 10.0) -> None:
        self.noise_a = float(noise_a)
        self.noise_b = float(noise_b)

    def set_noise_model(self, noise_a: float, noise_b: float) -> None:
        """Update noise model. Called by Pipeline.configure_sensor_model."""
        self.noise_a = float(noise_a)
        self.noise_b = float(noise_b)


class AnscombeForwardStage(_NoiseAdaptiveStage):
    """Noise-aware wrapper around anscombe_forward."""

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return anscombe_forward(image, noise_a=self.noise_a, noise_b=self.noise_b)

    @staticmethod
    def ops_count(shape: tuple[int, ...]) -> int:
        return anscombe_forward.ops_count(shape)


class AnscombeInverseStage(_NoiseAdaptiveStage):
    """Noise-aware wrapper around anscombe_inverse."""

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return anscombe_inverse(image, noise_a=self.noise_a, noise_b=self.noise_b)

    @staticmethod
    def ops_count(shape: tuple[int, ...]) -> int:
        return anscombe_inverse.ops_count(shape)


class BM3DVSTDenoiseStage(_NoiseAdaptiveStage):
    """Noise-aware wrapper around bm3d_vst_denoise."""

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return bm3d_vst_denoise(image, noise_a=self.noise_a, noise_b=self.noise_b)

    @staticmethod
    def ops_count(shape: tuple[int, ...]) -> int:
        return bm3d_vst_denoise.ops_count(shape)


class WaveletVSTDenoiseStage(_NoiseAdaptiveStage):
    """Noise-aware wrapper around wavelet_vst_denoise.

    Bundled so an adaptive run never exposes the float-typed
    stabilized-domain image as a level boundary (blob detector is
    uint8-only).
    """

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return wavelet_vst_denoise(image, noise_a=self.noise_a, noise_b=self.noise_b)

    @staticmethod
    def ops_count(shape: tuple[int, ...]) -> int:
        return wavelet_vst_denoise.ops_count(shape)


# ---------------------------------------------------------------------
# Multi-frame / stateful stages
# ---------------------------------------------------------------------


class TemporalAverage:
    """
    Exponential moving average (EMA) across successive pipeline calls.

    Each call updates a float32 accumulator A with the incoming frame
    F as
        A <- (1 - alpha) * A + alpha * F
        output = clip(A, 0, 255) cast to uint8

    backed by cv2.accumulateWeighted. Qualitative behavior of alpha:

        alpha -> 1    no history; passes the new frame through
        alpha -> 0    fully smoothed; slow to follow scene motion

    The accumulator is seeded from the first frame, so the first
    output equals that frame unchanged. If the input shape changes
    between calls (e.g. running multiple sims in one process) the
    accumulator resets automatically.
    """

    def __init__(self, alpha: float = 0.25) -> None:
        """
        Store alpha and defer the accumulator until the first call.

        Raises:
            ValueError: if alpha is outside (0, 1].
        """
        if not 0.0 < alpha <= 1.0:
            raise ValueError(
                f"TemporalAverage.alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self._accum: np.ndarray | None = None

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Apply one EMA step and return the smoothed image.

        On the first call (or after a shape change) the accumulator is
        seeded from image and returned unchanged. Afterwards each call
        updates the accumulator via cv2.accumulateWeighted.
        """
        if self._accum is None or self._accum.shape != image.shape:
            self._accum = image.astype(np.float32)
            return image
        cv2.accumulateWeighted(image, self._accum, self.alpha)
        return np.clip(self._accum, 0, 255).astype(np.uint8)

    # accumulateWeighted is 2 ops/pixel (mul + add); clip is 2N; cast
    # back to uint8 is N. First-call path is just a cast (N) - treat
    # the steady-state formula as representative.
    @staticmethod
    def ops_count(shape: tuple[int, ...]) -> int:
        """
        Analytical op count for one steady-state EMA update on an
        image of this shape.

        Formula:

            ops = 5 * N

        with N = H*W. Biased low for the first call (which just seeds
        the accumulator at N ops) and for any call where the input
        shape changes (also a reseed). Over a typical multi-frame run
        the steady-state formula dominates, so treating every call as
        steady-state is acceptable.
        """
        return 5 * _n_pixels(shape)


# ---------------------------------------------------------------------
# Registry - callable factories so stateful steps get fresh state per
# AdaptivePolicy instance rather than sharing across runs.
# ---------------------------------------------------------------------


# Each registry entry is a zero-arg factory: calling it returns the
# callable actually used in the pipeline. For stateless functions the
# factory trivially returns the function itself; for stateful classes
# it instantiates one. This means running multiple AdaptivePolicy
# instances (e.g. different CLI modes in the same process) does not
# cross-contaminate state.
PIPELINE_REGISTRY: dict[str, callable] = {
    # Sensor calibration
    "black_level_subtract": lambda: black_level_subtract,
    # Denoisers, cheap -> expensive
    "gaussian_denoise":   lambda: gaussian_denoise,
    "median_denoise":     lambda: median_denoise,
    "bilateral_denoise":  lambda: bilateral_denoise,
    "guided_filter":      lambda: guided_filter,
    "wavelet_denoise":    lambda: wavelet_denoise,
    "nl_means_denoise":   lambda: nl_means_denoise,
    "bm3d_denoise":       lambda: bm3d_denoise,
    "bm3d_vst_denoise":   BM3DVSTDenoiseStage,
    "wavelet_vst_denoise": WaveletVSTDenoiseStage,
    # Variance-stabilizing transform (paired with a Gaussian-noise
    # denoiser; usually wrapped together via bm3d_vst_denoise)
    "anscombe_forward":   AnscombeForwardStage,
    "anscombe_inverse":   AnscombeInverseStage,
    # Blob prefilters (matched to SimpleBlobDetector)
    "top_hat":            lambda: top_hat,
    "dog_filter":         lambda: dog_filter,
    # Contrast / tone-mapping
    "gamma_correction":   lambda: gamma_correction,
    "histogram_equalize": lambda: histogram_equalize,
    "clahe":              lambda: clahe,
    "retinex":            lambda: single_scale_retinex,
    "multi_scale_retinex": lambda: multi_scale_retinex,
    # Multi-frame
    "temporal_average":   TemporalAverage}


def resolve_pipeline(names: list[str]) -> list[tuple[str, callable]]:
    """
    Map a list of step names to (name, callable) pairs.

    Calls each factory in PIPELINE_REGISTRY so any stateful step gets
    a fresh instance for the returned pipeline. Raises ValueError if
    any requested name is not in the registry.
    """
    unknown = [n for n in names if n not in PIPELINE_REGISTRY]
    if unknown:
        raise ValueError(f"unknown pipeline step(s): {unknown}. "
                         f"Known: {sorted(PIPELINE_REGISTRY)}")
    return [(n, PIPELINE_REGISTRY[n]()) for n in names]
