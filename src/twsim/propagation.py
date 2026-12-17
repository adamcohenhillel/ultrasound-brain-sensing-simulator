"""Generate the 2 MHz broadside array fields for a single prepared anatomy or water."""

import argparse
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

from .physics import element_centers_m

DX = 0.12e-3  # metres
FREQUENCY = 2.0e6  # Hz
DT = 0.25 * DX / 4500.0
NT = 11700  # 78 microseconds
SOURCE_PA = 1e5
SHAPE = (527, 380, 380)  # unpadded (depth, anterior, superior)
FACE = 25
PML = 20
X = -3e-3 + DX * np.arange(SHAPE[0])
U = DX * (np.arange(SHAPE[1]) - SHAPE[1] // 2)
ALPHA_POWER = 1.1
WATER, FAT, MUSCLE, BRAIN, BONE = range(5)


def sample_ct(volume, probe_to_voxel):
    """Trilinearly sample CT in HU using an affine from probe mm to voxel indices."""
    affine = np.asarray(probe_to_voxel, dtype=float)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Expected a finite 4 by 4 probe-to-voxel affine")
    if volume.ndim != 3 or not np.allclose(affine[3], [0, 0, 0, 1]):
        raise ValueError("Expected a 3D volume and a homogeneous affine")
    origin_mm = np.array([X[0], U[0], U[0]]) * 1e3
    return ndimage.affine_transform(
        volume,
        affine[:3, :3] * (DX * 1e3),
        offset=affine[:3, :3].dot(origin_mm) + affine[:3, 3],
        output_shape=SHAPE,
        output=np.float32,
        order=1,
        mode="constant",
        cval=-1024,
    )


def _density(hu):
    """Schneider piecewise approximation used by k-Wave, in kg/m³."""
    x = np.asarray(hu, dtype=np.float64) + 1000.0
    density = np.empty_like(x)
    lo = -np.inf
    for hi, slope, intercept in (
        (930, 1.025793065681423, -5.680404011488714),
        (1098, 0.9082709691264, 103.6151457847139),
        (1260, 0.5108369316599, 539.9977189228704),
        (np.inf, 0.6625370912451, 348.8555178455294),
    ):
        selected = (x >= lo) & (x < hi)
        density[selected] = slope * x[selected] + intercept
        lo = hi
    return density


def _classify(hu):
    # Calculate the density mask one plane at a time. Keep bone components >= 8 mm³.
    bone = np.empty(hu.shape, dtype=bool)
    for i, plane in enumerate(hu):
        bone[i] = _density(plane) >= 1150
    labels, _ = ndimage.label(ndimage.binary_fill_holes(bone))
    keep = np.bincount(labels.ravel()) * (DX * 1e3) ** 3 >= 8.0
    keep[0] = False
    bone = keep[labels]
    del labels
    smooth = ndimage.gaussian_filter(hu, sigma=1e-3 / DX, output=np.float32)
    tissue = np.full(hu.shape, MUSCLE, dtype=np.int8)
    tissue[smooth < -30] = FAT
    first = bone.argmax(axis=0)
    behind = bone.any(axis=0)[None] & (np.arange(len(hu))[:, None, None] > first[None])
    tissue[behind] = BRAIN
    tissue[smooth < -200] = WATER
    tissue[bone] = BONE
    return tissue


def _medium(hu):
    tissue = np.zeros(SHAPE, dtype=np.int8) if hu is None else _classify(hu)
    speed = np.full(SHAPE, 1482.0, dtype=np.float32)
    density = np.full(SHAPE, 998.0, dtype=np.float32)
    alpha = np.full(SHAPE, 0.0022, dtype=np.float32)
    if hu is not None:
        # Convert attenuation in Np/m at the carrier to the k-Wave frequency law.
        mhz = FREQUENCY / 1e6
        for label, rho, c, a, b in (
            (FAT, 911.0, 1440.1875, 4.3578, 1.0861),
            (MUSCLE, 1090.4, 1588.43055555556, 7.1088, 1.0827),
            (BRAIN, 1045.5, 1546.32352941176, 6.8032, 1.3),
        ):
            mask = tissue == label
            speed[mask] = c
            density[mask] = rho
            alpha[mask] = a * mhz**b * 20 / math.log(10) / 100 / mhz**2
        bone = tissue == BONE
        if not bone.any():
            raise ValueError("No skull detected in this volume. Check HU units and placement.")
        rho = _density(np.maximum(hu[bone], 0))
        speed[bone] = 1.333 * rho + 166.7
        density[bone] = rho
        alpha[bone] = 13.3 / mhz
        # The study converted all labels in the CT grid, including coupling water.
        alpha *= mhz ** (2.0 - ALPHA_POWER)
    # Both runs have a 6 MRayl, nominally 2 mm backing and a two-voxel gap.
    patch = np.abs(U) <= 0.5 * 35.75e-3 + 0.5e-3
    plate = patch[:, None] & patch[None, :]
    back = slice(FACE - 2 - round(2e-3 / DX), FACE - 2)
    speed[back, plate] = 2000
    density[back, plate] = 3000
    alpha[back, plate] = 2.0
    if speed.max() > 4500:
        raise ValueError("Acoustic speed exceeds the bound for the fixed 150 MHz clock")
    return tissue, speed, density, alpha


def _aperture():
    """Return transmit mask and receive tap IDs on the unpadded face."""
    transmit = np.zeros(SHAPE[1:], dtype=bool)
    taps = np.full(SHAPE[1:], -1, dtype=np.int16)
    for element, center in enumerate(element_centers_m()):
        y, z = [np.flatnonzero(np.abs(U - v) <= 1e-3 + 1e-12) for v in center]
        transmit[np.ix_(y, z)] = True
        iy, iz = [(len(indices) - 1) % 3 // 2 for indices in (y, z)]
        taps[np.ix_(y[iy::3], z[iz::3])] = element
    return transmit, taps


def _indices(mask):
    """One-based, column-major element indices in the padded solver grid."""
    nx, ny, _ = np.array(SHAPE) + 2 * PML
    z, y = np.nonzero(mask.T)
    return FACE + PML + 1 + nx * (y + PML + ny * (z + PML))


def _pulse():
    time = np.arange(math.ceil((6 / FREQUENCY) / DT) + 10) * DT
    offset = time - 3.0 / FREQUENCY
    sigma = 0.7 / FREQUENCY
    envelope = np.exp(-0.5 * (offset / sigma) ** 2)
    signal = SOURCE_PA * envelope * np.sin(2 * np.pi * FREQUENCY * offset)
    signal[time > 3.0 / FREQUENCY + 5 * sigma] = 0
    return signal * (2 * DT / (3 * 1482 * DX))


def _write_input(file, speed, density, alpha, transmit, taps):
    """Write k-Wave HDF5 v1.2. Disk axes are reversed relative to the probe grid."""

    def write(name, values, integer=False):
        data = np.asarray(values, dtype=np.uint64 if integer else np.float32)
        ds = file.create_dataset(name, data=data.reshape((1,) * (3 - data.ndim) + data.shape))
        ds.attrs["data_type"] = np.bytes_("long" if integer else "float")
        ds.attrs["domain_type"] = np.bytes_("real")

    for name, value in dict(
        file_type="input",
        major_version="1",
        minor_version="2",
        created_by="twsim",
        file_description="Broadside array",
    ).items():
        file.attrs[name] = np.bytes_(value)
    pulse = _pulse()
    for name in ("ux", "uy", "uz", "sxx", "syy", "szz", "sxy", "sxz", "syz", "p0", "transducer"):
        write(name + "_source_flag", 0, True)
    for name in (
        "nonuniform_grid_flag",
        "nonlinear_flag",
        "elastic_flag",
        "axisymmetric_flag",
        "sensor_mask_type",
        "p_source_many",
    ):
        write(name, 0, True)
    write("p_source_flag", len(pulse), True)
    write("p_source_mode", 2, True)  # additive pressure with k-space correction
    write("absorbing_flag", 1, True)
    write("Nt", NT, True)
    write("dt", DT)
    write("alpha_power", ALPHA_POWER)
    write("c_ref", speed.max())
    write("sensor_mask_index", _indices(taps >= 0), True)
    write("p_source_index", _indices(transmit), True)
    write("p_source_input", pulse[:, None])
    write("c0", np.pad(speed, PML, mode="edge").T)
    write("alpha_coeff", np.pad(alpha, PML, mode="edge").T)
    padded = np.pad(density, PML, mode="edge")
    write("rho0", padded.T)
    # Average adjacent densities on each staggered grid, one axis at a time.
    for i, axis in enumerate("xyz"):
        write("N" + axis, padded.shape[i], True)
        write("d" + axis, DX)
        write("pml_" + axis + "_size", PML, True)
        write("pml_" + axis + "_alpha", 2)
        staggered = np.roll(padded, -1, axis=i)
        staggered += padded
        staggered *= 0.5
        write("rho0_sg" + axis, staggered.T)
        del staggered


def _reduce(file, taps, tissue, speed, water):
    # Preserve the order in the solver output when averaging taps on each element.
    ids = taps.T[taps.T >= 0]
    pressure = file["p"][()].squeeze()
    if pressure.shape == (NT, len(ids)):
        pressure = pressure.T
    if pressure.shape != (len(ids), NT):
        raise ValueError("Unexpected k-Wave pressure array dimensions")
    channels = np.empty((256, NT), dtype=np.float32)
    for e in range(256):
        channels[e] = np.mean(pressure[ids == e], axis=0, dtype=np.float64)
    del pressure
    interior = (slice(PML, -PML),) * 3
    magnitude = file["p_max_all"][interior]
    magnitude -= file["p_min_all"][interior]
    magnitude *= 0.5
    if (
        magnitude.T.shape != SHAPE
        or not np.isfinite(magnitude).all()
        or not np.isfinite(channels).all()
    ):
        raise ValueError("Unexpected or nonfinite solver output")
    x_out = np.arange(0.0, 0.060 + 1e-9, 0.5e-3)
    u_out = np.arange(-0.022, 0.022 + 1e-9, 0.5e-3)
    lateral = SHAPE[1] // 2 + u_out / DX
    points = np.meshgrid(FACE + x_out / DX, lateral, lateral, indexing="ij")
    sampled = ndimage.map_coordinates(magnitude.T, points, order=1, mode="nearest")
    result = dict(
        p_elem=channels,
        t=np.arange(NT, dtype=np.float32) * DT,
        tx_amp_0p5mm=(sampled / SOURCE_PA).astype(np.float16),
        elem_centers_m=element_centers_m().astype(np.float32),
        amp_unit=np.float32(SOURCE_PA),
        axis_cls=tissue[:, SHAPE[1] // 2, SHAPE[2] // 2],
        x=X.astype(np.float32),
        xo=x_out.astype(np.float32),
        uo=u_out.astype(np.float32),
        i0=np.int32(FACE),
        dx=np.float32(DX),
    )
    if not water:
        result["c_0p5mm"] = ndimage.map_coordinates(speed, points, order=1, mode="nearest").astype(
            np.float16
        )
        result["cls_0p5mm"] = ndimage.map_coordinates(tissue, points, order=0, mode="nearest")
    return result


def simulate(solver, output, *, hu=None):
    """Run one 2 MHz broadside simulation. Omit the aligned HU file for water."""
    import h5py

    solver = Path(solver).resolve(strict=True)
    output = Path(output)
    if not solver.is_file():
        raise ValueError("Supply the path of a local k-Wave executable")
    if output.exists():
        raise FileExistsError(output)
    if hu is not None:
        hu = np.load(hu, mmap_mode="r", allow_pickle=False)
        if hu.shape != SHAPE or hu.dtype != np.float32 or not np.isfinite(hu).all():
            raise ValueError(f"Expected a finite float32 HU volume shaped {SHAPE}")
    water = hu is None
    transmit, taps = _aperture()
    tissue, speed, density, alpha = _medium(hu)
    if np.any(tissue[FACE][transmit] != WATER):
        raise ValueError("Probe face touches tissue. Check orientation and coupling gap.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        source = Path(tmp) / "input.h5"
        measurements = Path(tmp) / "output.h5"
        with h5py.File(source, "w") as file:
            _write_input(file, speed, density, alpha, transmit, taps)
        del density, alpha, hu
        subprocess.run(
            [
                str(solver),
                "-i",
                str(source),
                "-o",
                str(measurements),
                "-s",
                "1",
                "-p",
                "--p_max_all",
                "--p_min_all",
            ],
            check=True,
        )
        with h5py.File(measurements, "r") as file:
            result = _reduce(file, taps, tissue, speed, water=water)
        archive = Path(tmp) / "field.npz"
        np.savez_compressed(archive, **result)
        output.hardlink_to(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", required=True, type=Path, help="local k-Wave executable")
    parser.add_argument("--output", required=True, type=Path, help="new NPZ field archive")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--hu", type=Path, help="probe-aligned CT in HU, float32 NPY")
    mode.add_argument("--water", action="store_true", help="matched backed water reference")
    args = parser.parse_args()
    simulate(args.solver, args.output, hu=args.hu)


if __name__ == "__main__":
    main()
