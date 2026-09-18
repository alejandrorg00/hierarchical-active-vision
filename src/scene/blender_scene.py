# -*- coding: utf-8 -*-
"""
Alejandro Rodriguez-Garcia 01/08/2026
    Blender scene and visualization utilities.

"""

import bpy

import numpy as np
import matplotlib.pyplot as plt
from bpy_extras.object_utils import world_to_camera_view
from matplotlib.collections import LineCollection

from mathutils import Matrix
from pathlib import Path

###  Blender Scene ###

# ----------------------------
# Clear scene
# ----------------------------
def ensure_object_mode():
    """ Ensure Blender is in OBJECT mode """
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
def clear_scene():
    """
        Remove all objects from the current scene
        Called at the beginning of an offline render/simulation to guarantee
        a clean, deterministic scene state.
    """
    ensure_object_mode()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    

def set_cycles_device(gpu_index: int, compute_device_type: str = "CUDA"):
    """ Select the active GPU device for Cycles rendering """
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = compute_device_type  # "CUDA"/"HIP"/"METAL"/"ONEAPI"
    prefs.get_devices()

    devices = prefs.devices
    for i, d in enumerate(devices):
        d["use"] = (i == int(gpu_index))
  
# ----------------------------
# Scene settings
# ----------------------------
def apply_settings(scn, rp):
    """
        Apply rendering configuration to a Blender scene.

        Parameters
        ----------
        scn : bpy.types.Scene (Target scene to configure)
        rp : dict (Rendering parameters dictionary. Keys are optional and only 
                   provided values are applied)       
        Adapted from Toys4K dataset.
    """

    # ----------------------------
    # Engine + device
    # ----------------------------
    scn.render.engine = rp.get("engine", "CYCLES")

    if hasattr(scn.cycles, "device"):
        scn.cycles.device = rp.get("rendering_device", "GPU")

    # ----------------------------
    # Reproducibility
    # ----------------------------
    if "seed" in rp and hasattr(scn.cycles, "seed"):
        scn.cycles.seed = int(rp["seed"])
    if "use_animated_seed" in rp and hasattr(scn.cycles, "use_animated_seed"):
        scn.cycles.use_animated_seed = bool(rp["use_animated_seed"])

    # ----------------------------
    # Color management (view settings)
    # ----------------------------
    vs = scn.view_settings
    if "view_transform" in rp:
        vs.view_transform = rp["view_transform"]
    if "look" in rp:
        vs.look = rp["look"]
    if "exposure" in rp:
        vs.exposure = float(rp["exposure"])
    if "gamma" in rp:
        vs.gamma = float(rp["gamma"])

    # ----------------------------
    # Output format
    # ----------------------------
    img = scn.render.image_settings
    if "file_format" in rp:
        img.file_format = rp["file_format"]
    if "color_depth" in rp:
        img.color_depth = str(rp["color_depth"])
    if "color_mode" in rp:
        img.color_mode = rp["color_mode"]

    # ----------------------------
    # Resolution
    # ----------------------------
    if "resolution_x" in rp and "resolution_y" in rp:
        scn.render.resolution_x = int(rp["resolution_x"])
        scn.render.resolution_y = int(rp["resolution_y"])
    elif "resolution" in rp:
        scn.render.resolution_x = int(rp["resolution"])
        scn.render.resolution_y = int(rp["resolution"])

    if "resolution_percentage" in rp:
        scn.render.resolution_percentage = int(rp["resolution_percentage"])

    if "use_persistent_data" in rp:
        scn.render.use_persistent_data = bool(rp["use_persistent_data"])

    # ----------------------------
    # ViewLayer (samples + denoise)
    # ----------------------------
    vl = scn.view_layers.get(rp.get("view_layer_name", "ViewLayer")) or scn.view_layers[0]

    if "render_samples" in rp and hasattr(vl, "samples"):
        vl.samples = int(rp["render_samples"])

    if hasattr(vl, "cycles"):
        if "use_denoising" in rp:
            vl.cycles.use_denoising = bool(rp["use_denoising"])
        if "denoising_radius" in rp and hasattr(vl.cycles, "denoising_radius"):
            vl.cycles.denoising_radius = int(rp["denoising_radius"])

    # ----------------------------
    # Cycles settings
    # ----------------------------
    c = scn.cycles
    if "use_spatial_splits" in rp and hasattr(c, "debug_use_spatial_splits"):
        c.debug_use_spatial_splits = bool(rp["use_spatial_splits"])

    for k in ["max_bounces", "transparent_max_bounces", "glossy_bounces", "min_bounces", "transmission_bounces"]:
        if k in rp and hasattr(c, k):
            setattr(c, k, int(rp[k]))

    # Caustics (version dependent)
    if "use_caustics_refractive" in rp and hasattr(c, "caustics_refractive"):
        c.caustics_refractive = bool(rp["use_caustics_refractive"])
    if "use_caustics_reflective" in rp and hasattr(c, "caustics_reflective"):
        c.caustics_reflective = bool(rp["use_caustics_reflective"])

    # Film transparent (version dependent)
    if "use_film_transparent" in rp:
        if hasattr(c, "film_transparent"):
            c.film_transparent = bool(rp["use_film_transparent"])
        elif hasattr(scn.render, "film_transparent"):
            scn.render.film_transparent = bool(rp["use_film_transparent"])

    # ----------------------------
    # World background
    # ----------------------------
    if rp.get("set_world_background", True) and scn.world is not None:
        scn.world.use_nodes = True
        bg = scn.world.node_tree.nodes.get("Background")
        if bg is not None:
            if "background_color" in rp:
                bg.inputs["Color"].default_value = tuple(rp["background_color"])
            if "background_strength" in rp:
                bg.inputs["Strength"].default_value = float(rp["background_strength"])

# ----------------------------
# Object loading
# ----------------------------
def load_obj(scn, path, dataset_type):
    """
    Loads an object for either ShapeNet, ModelNet or Toys

    Inputs:
        scn - bpy.context.scene object
        path - absolute path to load from
        dataset_type - "toys", "modelnet" or "shapenet" string
                       used to determine initial transform after loading
    Adapted from Toys4k dataset
    """

    if dataset_type == "toys":

        # Track what exists BEFORE loading so we can isolate newly loaded objects
        before_names = set(bpy.data.objects.keys())

        with bpy.data.libraries.load(path, link=False) as (data_from, data_to):
            data_to.objects = [name for name in data_from.objects]

        # Link all loaded objects to the scene collection
        for o in data_to.objects:
            if o is not None:
                try:
                    scn.collection.objects.link(o)
                except RuntimeError:
                    # Already linked
                    pass

        # Prefer meshes among JUST loaded objects
        loaded_objs = [o for o in data_to.objects if o is not None]
        meshes = [
            o for o in loaded_objs
            if o.type == "MESH" and o.data is not None and len(o.data.vertices) > 0
        ]

        # Fallback: if the .blend uses collection instances or odd linking, search newly added datablocks
        if not meshes:
            after_names = set(bpy.data.objects.keys())
            new_names = list(after_names - before_names)
            new_objs = [bpy.data.objects[n] for n in new_names]
            meshes = [
                o for o in new_objs
                if o.type == "MESH" and o.data is not None and len(o.data.vertices) > 0
            ]

        if not meshes:
            # Last resort: any mesh in scene (avoid lights/empties)
            meshes = [
                o for o in bpy.data.objects
                if o.type == "MESH" and o.data is not None and len(o.data.vertices) > 0
            ]

        if not meshes:
            # Helpful debug
            print("[load_obj/toys] Loaded objects were:")
            for o in loaded_objs:
                print(" -", o.name, o.type, "data:", type(o.data).__name__ if o.data else None)
            raise RuntimeError(f"[load_obj/toys] No MESH with vertices found in: {path}")

        # If multiple meshes, pick the largest one (most vertices)
        obj = sorted(meshes, key=lambda m: len(m.data.vertices), reverse=True)[0]
        obj.name = "object"

        obj.rotation_mode = "XYZ"
        obj.rotation_euler = (np.radians(-90), 0, 0)

        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
        obj.location = (0, 0, 0)
        bpy.ops.object.transform_apply(scale=True, location=True, rotation=True)

        return obj

    if dataset_type == "modelnet":
        # Track existing meshes before import to isolate newly imported object(s)
        before_names = set(bpy.data.objects.keys())

        bpy.ops.import_scene.obj(filepath=path)

        after_names = set(bpy.data.objects.keys())
        new_names = list(after_names - before_names)
        new_objs = [bpy.data.objects[n] for n in new_names]

        meshes = [
            o for o in new_objs
            if o.type == "MESH" and o.data is not None and len(o.data.vertices) > 0
        ]
        if not meshes:
            meshes = [
                o for o in bpy.data.objects
                if o.type == "MESH" and o.data is not None and len(o.data.vertices) > 0
            ]
        if not meshes:
            raise RuntimeError(f"[load_obj/modelnet] No MESH with vertices loaded from: {path}")

        obj = sorted(meshes, key=lambda m: len(m.data.vertices), reverse=True)[0]
        obj.name = "object"

        obj.rotation_mode = "XYZ"
        obj.rotation_euler = (np.radians(-90), np.radians(180), 0)

        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
        obj.location = (0, 0, 0)
        bpy.ops.object.transform_apply(scale=True, location=True, rotation=True)

        return obj

    if dataset_type == "shapenet":
        before_names = set(bpy.data.objects.keys())

        bpy.ops.import_scene.obj(filepath=path)

        after_names = set(bpy.data.objects.keys())
        new_names = list(after_names - before_names)
        new_objs = [bpy.data.objects[n] for n in new_names]

        meshes = [
            o for o in new_objs
            if o.type == "MESH" and o.data is not None and len(o.data.vertices) > 0
        ]
        if not meshes:
            meshes = [
                o for o in bpy.data.objects
                if o.type == "MESH" and o.data is not None and len(o.data.vertices) > 0
            ]
        if not meshes:
            raise RuntimeError(f"[load_obj/shapenet] No MESH with vertices loaded from: {path}")

        obj = sorted(meshes, key=lambda m: len(m.data.vertices), reverse=True)[0]
        obj.name = "object"

        obj.rotation_mode = "XYZ"
        obj.rotation_euler = (0, np.radians(180), 0)

        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
        obj.location = (0, 0, 0)
        bpy.ops.object.transform_apply(scale=True, location=True, rotation=True)

        return obj

    raise ValueError(f"Unknown dataset_type: {dataset_type}")

###  Blender Assets ###

# ----------------------------
# Light
# ----------------------------
def make_area_lamp(location, rotation, size_x=0, size_y=0, strength=10, temp=5000):
    """
        Makes an area lamp.
        inputs:
            location  - (x,y,z) location of area light
            rotation  - (x,y,z) rotation of area light in radians
            size_x    - size in x direction of area light
            size_y    - size in y direction of area light
            strength  - strength (brightness) of area light
            temp      - color temperature in Kelvin of area light
        Adapted from Toys4K dataset.
    """

    # initialize ligth and set size
    bpy.context.view_layer.objects.active = None
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.light_add(type="AREA", location=location, rotation=rotation)

    lamp = bpy.data.lights[bpy.context.active_object.name]
    lamp.shape = "RECTANGLE"
    lamp.size = size_x
    lamp.size_y = size_y

    # create blackbody nodes for color temperature control
    lamp.use_nodes = True
    nodes = lamp.node_tree.nodes

    for node in nodes:
        nodes.remove(node)

    node_blackbody = nodes.new(type="ShaderNodeBlackbody")
    node_emission = nodes.new(type="ShaderNodeEmission")
    node_output = nodes.new(type="ShaderNodeOutputLight")

    node_output.location[1] = 400
    node_emission.location[1] = 200

    lamp.node_tree.links.new(node_blackbody.outputs[0], node_emission.inputs[0])
    lamp.node_tree.links.new(node_emission.outputs[0], node_output.inputs[0])

    node_emission.inputs[1].default_value = strength
    node_blackbody.inputs[0].default_value = temp
    lamp_obj = bpy.data.objects[lamp.name]
    lamp_obj.select_set(False)

# ----------------------------
# Object orientation
# ----------------------------
def apply_rot(obj, axis, angle):
    """
        Object orientation
        inputs:
            obj   - bpy.data.objects object to rotate globally
            axis  - axis along which to rotate - 'X', 'Y', or 'Z'
            angle - angle in global coordinates along axis in degrees
        Adapted from Toys4K dataset
    """

    rot_mat = Matrix.Rotation(np.radians(angle), 4, axis)

    o_loc, o_rot, o_scl = obj.matrix_world.decompose()
    o_loc_mat = Matrix.Translation(o_loc)
    o_rot_mat = o_rot.to_matrix().to_4x4()
    o_scl_mat = (
        Matrix.Scale(o_scl[0], 4, (1, 0, 0))
        @ Matrix.Scale(o_scl[1], 4, (0, 1, 0))
        @ Matrix.Scale(o_scl[2], 4, (0, 0, 1))
    )

    # assemble the new matrix
    obj.matrix_world = o_loc_mat @ rot_mat @ o_rot_mat @ o_scl_mat

def reset_rot(obj):
    """ Reset rotation """
    obj.rotation_euler = (0, 0, 0)

# ----------------------------
# Camera projection
# ----------------------------
def world_to_pixel(scene, cam_obj, world_co, W, H):
    """ Project world coordinate to image pixels (origin top-left) """
    co_ndc = world_to_camera_view(scene, cam_obj, world_co)  # x,y in [0,1]
    x_px = float(co_ndc.x) * float(W)
    y_px = (1.0 - float(co_ndc.y)) * float(H)
    return x_px, y_px


# ----------------------------
# Mask helper
# ----------------------------
def render_object_mask_current_view(scn, out_path):
    import bpy
    import cv2
    import numpy as np

    old_filepath = scn.render.filepath
    old_file_format = scn.render.image_settings.file_format
    old_color_mode = scn.render.image_settings.color_mode
    old_film_transparent = scn.render.film_transparent

    try:
        scn.render.filepath = str(out_path)
        scn.render.image_settings.file_format = "PNG"
        scn.render.image_settings.color_mode = "RGBA"
        scn.render.film_transparent = True

        bpy.ops.render.render(write_still=True)

        rgba = cv2.imread(str(out_path), cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
            raise RuntimeError(f"Could not read RGBA render from {out_path}")

        alpha = rgba[:, :, 3]
        mask = (alpha > 0).astype(np.uint8)
        return mask

    finally:
        scn.render.filepath = old_filepath
        scn.render.image_settings.file_format = old_file_format
        scn.render.image_settings.color_mode = old_color_mode
        scn.render.film_transparent = old_film_transparent

# ----------------------------
# Plotting
# ----------------------------


def plot_scanpath(
    xy_px,                 # (T,2)
    t=None,                # (T,)
    W=None, H=None,        # image size
    out_png="scanpath.png",
    stride=1,
    ROI=True,              # NEW: zoom or full image
    roi_frac=0.1,         # 1% when ROI=True
    cmap="jet",
    line_width=2.0,
):
    """
        Plot a 2D scanpath from pixel coordinates.

        Args:
            xy_px: (T,2) positions in pixels (x right, y down)
            t: optional timestamps or frame indices (color-coded)
            W, H: full image width and height (px)
            out_png: output filename
            stride: temporal subsampling factor
            ROI: if True, zoom around initial fixation
            roi_frac: ROI size as fraction of image size
            cmap: colormap for time coloring
            line_width: trajectory line width

        Saves the figure and returns the output path.
    """
    xy = np.asarray(xy_px, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("xy_px must have shape (T, 2)")

    if stride > 1:
        xy = xy[::stride]
        if t is not None:
            t = np.asarray(t)[::stride]

    T = xy.shape[0]
    if t is None:
        t = np.arange(T, dtype=np.float32)
    else:
        t = np.asarray(t, dtype=np.float32)

    if W is None or H is None:
        raise ValueError("W and H must be provided")

    # ----- choose coords (ROI vs full image) -----
    if ROI:
        cx, cy = xy[0]
        roi_w = roi_frac * W
        roi_h = roi_frac * H
        x0 = cx - roi_w / 2
        y0 = cy - roi_h / 2
        xy_plot = xy.copy()
        xy_plot[:, 0] -= x0
        xy_plot[:, 1] -= y0
        xlim = (0, roi_w)
        ylim = (roi_h, 0)
        xlabel = "x (ROI px)"
        ylabel = "y (ROI px)"
        title = "Scanpath (ROI)"
    else:
        xy_plot = xy
        xlim = (0, W)
        ylim = (H, 0)
        xlabel = "x (px)"
        ylabel = "y (px)"
        title = "Scanpath (full frame)"

    # ----- colored line by time -----
    points = xy_plot.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    norm = plt.Normalize(t.min(), t.max())
    lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=line_width)
    lc.set_array(t[:-1])

    # ----- plot -----
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.add_collection(lc)

    # start (square)
    ax.scatter(
        xy_plot[0, 0], xy_plot[0, 1],
        marker="s", s=10,
        facecolor="white", edgecolor="black",
        zorder=5, label="start"
    )
    # end (cross)
    ax.scatter(
        xy_plot[-1, 0], xy_plot[-1, 1],
        marker="x", s=10,
        color="black", linewidths=2,
        zorder=5, label="end"
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)

    cbar = fig.colorbar(lc, ax=ax, pad=0.02)
    cbar.set_label("time")

    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def pngs_to_gif(png_dir: Path, out_gif: Path, fps: float, pattern: str):
    """Generate a GIF from PNGs, normalizing channels and padding dimensions.

    Attention/debug frames can legitimately have different widths. Every frame
    is converted to RGB and padded on the bottom/right to the largest height and
    width before GIF encoding.
    """
    import numpy as np

    png_dir = Path(png_dir)
    out_gif = Path(out_gif)
    frames = sorted(png_dir.glob(pattern))
    if not frames:
        print(f"[pngs_to_gif] No PNGs found in {png_dir} with pattern {pattern}")
        return None

    try:
        import imageio.v2 as imageio
    except Exception as exc:
        raise RuntimeError(
            "GIF writing requires imageio. Install it with: pip install imageio\n"
            f"Original error: {exc}"
        ) from exc

    def as_rgb(image):
        image = np.asarray(image)
        if image.ndim == 2:
            return np.repeat(image[..., None], 3, axis=2)
        if image.ndim != 3:
            raise ValueError(f"Unsupported image shape for GIF: {image.shape}")
        if image.shape[2] == 1:
            return np.repeat(image, 3, axis=2)
        if image.shape[2] >= 3:
            return image[..., :3]
        raise ValueError(f"Unsupported channel count for GIF: {image.shape}")

    images = [as_rgb(imageio.imread(str(path))) for path in frames]
    max_h = max(image.shape[0] for image in images)
    max_w = max(image.shape[1] for image in images)

    normalized = []
    for image in images:
        canvas = np.zeros((max_h, max_w, 3), dtype=np.uint8)
        image_u8 = np.clip(image, 0, 255).astype(np.uint8, copy=False)
        h, w = image_u8.shape[:2]
        canvas[:h, :w] = image_u8
        normalized.append(canvas)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    duration = 1.0 / float(fps)
    imageio.mimsave(str(out_gif), normalized, duration=duration, loop=0)
    print(f"[pngs_to_gif] Wrote {out_gif}")
    return str(out_gif)

def eventbuffer_to_image(ev_buf, H, W, scale=255):
    """ Convert an EventBuffer into a 2D histogram image (H, W) """
    if ev_buf.i > 0:
        x = ev_buf.get_x().astype(np.int32)
        y = ev_buf.get_y().astype(np.int32)

        valid = (0 <= x) & (x < W) & (0 <= y) & (y < H)
        x = x[valid]
        y = y[valid]

        frame = np.histogram2d(
            y, x,
            bins=[np.arange(H + 1), np.arange(W + 1)]
        )[0]
    else:
        frame = np.zeros((H, W), dtype=np.float32)

    img = np.clip(frame * scale, 0, 255).astype(np.uint8)
    return img


# -----------------------------------------------------------------------------
# Public camera and rendering helpers
# -----------------------------------------------------------------------------
def create_camera(
    location=(0.0, 0.0, 1.5),
    target=(0.0, 0.0, 0.0),
    focal_length=50.0,
    sensor_width_mm=32.0,
    sensor_height_mm=None,
    name="Sensor",
):
    """Create and orient a Blender camera for the public rendering API."""
    from mathutils import Vector

    cam_data = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam)

    cam.location = Vector(tuple(float(v) for v in location))
    cam.data.lens = float(focal_length)
    cam.data.sensor_width = float(sensor_width_mm)
    if sensor_height_mm is not None:
        cam.data.sensor_height = float(sensor_height_mm)

    cam.rotation_mode = "QUATERNION"
    look_at(cam, target)
    bpy.context.scene.camera = cam
    return cam


def look_at(obj, target=(0.0, 0.0, 0.0)):
    """Orient local -Z toward target, using local Y as up."""
    from mathutils import Vector

    target_v = Vector(tuple(float(v) for v in target))
    direction = target_v - obj.location
    if direction.length == 0:
        raise ValueError("Camera location and camera_target cannot be identical.")
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")


def configure_simple_render(
    scene,
    resolution=128,
    samples=256,
    use_gpu=True,
    gpu_index=0,
    background_color=(0.5, 0.5, 0.5, 1.0),
    background_strength=1.0,
):
    """Configure the subset of ActiveVisSim Cycles settings exposed by this repository."""
    scene.render.engine = "CYCLES"
    if hasattr(scene.cycles, "device"):
        scene.cycles.device = "GPU" if use_gpu else "CPU"

    if use_gpu:
        try:
            set_cycles_device(int(gpu_index), compute_device_type="CUDA")
        except Exception as exc:
            print(f"WARNING: CUDA device selection failed; Blender will use its current device: {exc}")

    rp = {
        "background_color": tuple(background_color),
        "background_strength": float(background_strength),
        "use_persistent_data": True,
        "transparent_min_bounces": 2,
        "color_mode": "RGBA",
        "max_bounces": 2,
        "render_samples": int(samples),
        "use_spatial_splits": True,
        "transparent_max_bounces": 2,
        "rendering_device": "GPU" if use_gpu else "CPU",
        "use_caustics_refractive": False,
        "resolution_percentage": 100,
        "denoising_radius": 5,
        "glossy_bounces": 2,
        "min_bounces": 2,
        "transmission_bounces": 2,
        "use_film_transparent": False,
        "use_denoising": True,
        "use_caustics_reflective": False,
        "resolution": int(resolution),
    }
    apply_settings(scene, rp)
    scene.render.image_settings.file_format = "PNG"
    return scene