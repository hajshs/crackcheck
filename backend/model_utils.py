"""
model_utils.py
CrackCheck ResNet-18 inference, Grad-CAM, and approximate pixel measurement.

Example:
    from model_utils import CrackCheckModel

    crackcheck = CrackCheckModel("crackcheck_final_model.pth")
    report, prediction, measurement, gradcam = crackcheck.analyze("wall.jpg")

Notes:
- The classifier predicts: Normal, Minor Crack, or Major Crack.
- Pixel measurements are approximate and intended for clear, close-up images.
- They are not real-world millimeter measurements unless a scale reference is used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.filters import frangi
from skimage.morphology import skeletonize
from torch import nn
from torchvision import models, transforms


ImageInput = Union[str, Path, Image.Image]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_CLASS_NAMES = ["Normal", "Minor Crack", "Major Crack"]

RECOMMENDATIONS = {
    "Normal": (
        "No visible structural cracking detected. "
        "Routine periodic inspection is sufficient."
    ),
    "Minor Crack": (
        "Minor surface cracking detected. Monitor crack progression and "
        "schedule a follow-up visual inspection within the next maintenance cycle."
    ),
    "Major Crack": (
        "Immediate structural inspection is recommended. Engage a qualified "
        "structural engineer to assess the affected wall."
    ),
}

MEASUREMENT_LIMITATION = (
    "Approximate pixel-based measurement only. Results may be affected by "
    "lighting, wall texture, shadows, image resolution, camera distance, "
    "and background objects."
)


def get_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Return the requested device or automatically select CUDA when available."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return torch.device(device)


def _load_pil_image(image_input: ImageInput) -> Image.Image:
    """Load an image path or copy a PIL image as RGB."""
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)

        if not path.exists():
            raise FileNotFoundError(f"Image file was not found: {path}")

        return Image.open(path).convert("RGB")

    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")

    raise TypeError(
        "image_input must be a file path, pathlib.Path, or PIL.Image.Image."
    )


def _normalize_map(array: np.ndarray) -> np.ndarray:
    """Normalize a numeric array to the range 0 to 1."""
    array = np.asarray(array, dtype=np.float32)

    minimum = float(array.min())
    maximum = float(array.max())

    if maximum - minimum < 1e-8:
        return np.zeros_like(array, dtype=np.float32)

    return (array - minimum) / (maximum - minimum)


def build_resnet18(
    num_classes: int,
    pretrained: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    """Build the same ResNet-18 architecture used in the CrackCheck notebook."""
    weights = (
        models.ResNet18_Weights.IMAGENET1K_V1
        if pretrained
        else None
    )

    model = models.resnet18(weights=weights)
    input_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(input_features, num_classes),
    )

    return model


def load_final_model(
    bundle_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load crackcheck_final_model.pth.

    The saved bundle is expected to contain:
        model_state_dict
        class_names
        img_size
        normalize_mean
        normalize_std
    """
    resolved_device = get_device(device)
    bundle_path = Path(bundle_path)

    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle was not found: {bundle_path}")

    try:
        bundle = torch.load(
            bundle_path,
            map_location=resolved_device,
            weights_only=False,
        )
    except TypeError:
        bundle = torch.load(
            bundle_path,
            map_location=resolved_device,
        )

    if "model_state_dict" not in bundle:
        raise KeyError("The model bundle does not contain 'model_state_dict'.")

    class_names = bundle.get(
        "class_names",
        DEFAULT_CLASS_NAMES,
    )

    model = build_resnet18(
        num_classes=len(class_names),
        pretrained=False,
    )

    model.load_state_dict(bundle["model_state_dict"])
    model = model.to(resolved_device)
    model.eval()

    bundle["class_names"] = class_names
    bundle.setdefault("img_size", 224)
    bundle.setdefault("normalize_mean", IMAGENET_MEAN)
    bundle.setdefault("normalize_std", IMAGENET_STD)
    bundle["device"] = str(resolved_device)

    return model, bundle


def preprocess_image(
    image_input: ImageInput,
    img_size: int = 224,
    mean: Optional[list[float]] = None,
    std: Optional[list[float]] = None,
) -> Tuple[Image.Image, torch.Tensor]:
    """Prepare one image for ResNet-18 inference."""
    mean = mean or IMAGENET_MEAN
    std = std or IMAGENET_STD

    original_image = _load_pil_image(image_input)

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    tensor = transform(original_image).unsqueeze(0)

    return original_image, tensor


@torch.inference_mode()
def predict_image(
    image_input: ImageInput,
    model: nn.Module,
    class_names: list[str],
    device: Optional[Union[str, torch.device]] = None,
    img_size: int = 224,
    mean: Optional[list[float]] = None,
    std: Optional[list[float]] = None,
) -> Dict[str, Any]:
    """Run ResNet-18 inference on a single wall image."""
    resolved_device = get_device(device)

    model.eval()

    original_image, tensor = preprocess_image(
        image_input=image_input,
        img_size=img_size,
        mean=mean,
        std=std,
    )

    tensor = tensor.to(resolved_device)

    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    predicted_index = int(np.argmax(probabilities))

    return {
        "prediction": class_names[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            class_names[index]: float(probabilities[index])
            for index in range(len(class_names))
        },
        "pred_idx": predicted_index,
        "original_image": original_image,
    }


def generate_gradcam(
    image_input: ImageInput,
    model: nn.Module,
    class_names: list[str],
    device: Optional[Union[str, torch.device]] = None,
    img_size: int = 224,
    mean: Optional[list[float]] = None,
    std: Optional[list[float]] = None,
    target_layer: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """
    Generate Grad-CAM without requiring the pytorch-grad-cam package.

    By default, the final block of ResNet-18 layer4 is used.
    """
    resolved_device = get_device(device)
    mean = mean or IMAGENET_MEAN
    std = std or IMAGENET_STD

    model.eval()

    if target_layer is None:
        if not hasattr(model, "layer4"):
            raise AttributeError(
                "The model does not contain layer4. Pass target_layer manually."
            )

        target_layer = model.layer4[-1]

    original_image, tensor = preprocess_image(
        image_input=image_input,
        img_size=img_size,
        mean=mean,
        std=std,
    )

    tensor = tensor.to(resolved_device)
    activations: Dict[str, torch.Tensor] = {}
    gradients: Dict[str, torch.Tensor] = {}

    def forward_hook(
        module: nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        activations["value"] = output

    def backward_hook(
        module: nn.Module,
        grad_input: Tuple[Optional[torch.Tensor], ...],
        grad_output: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_output[0] is not None:
            gradients["value"] = grad_output[0]

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)

        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted_index = int(torch.argmax(probabilities).item())

        target_score = logits[0, predicted_index]
        target_score.backward()

        if "value" not in activations or "value" not in gradients:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        captured_activations = activations["value"]
        captured_gradients = gradients["value"]

        weights = captured_gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = (
            weights * captured_activations
        ).sum(dim=1, keepdim=True)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        grayscale_cam = cam.detach().cpu().numpy()
        grayscale_cam = _normalize_map(grayscale_cam)

    finally:
        forward_handle.remove()
        backward_handle.remove()

    resized_original = np.array(
        original_image.resize((img_size, img_size))
    )

    heatmap = cv2.applyColorMap(
        np.uint8(255 * grayscale_cam),
        cv2.COLORMAP_JET,
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB,
    )

    overlay = cv2.addWeighted(
        resized_original,
        0.55,
        heatmap,
        0.45,
        0,
    )

    return {
        "prediction": class_names[predicted_index],
        "confidence": float(probabilities[predicted_index].detach().cpu().item()),
        "pred_idx": predicted_index,
        "grayscale_cam": grayscale_cam,
        "overlay": overlay,
        "resized_original": resized_original,
    }


def _get_connected_components(
    binary_mask: np.ndarray,
    minimum_area: int = 6,
) -> list[np.ndarray]:
    """Return connected components while ignoring very small noise."""
    count, labels, statistics, _ = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8,
    )

    components: list[np.ndarray] = []

    for label_index in range(1, count):
        component_area = statistics[
            label_index,
            cv2.CC_STAT_AREA,
        ]

        if component_area < minimum_area:
            continue

        component = (
            labels == label_index
        ).astype(np.uint8) * 255

        components.append(component)

    return components


def _find_skeleton_endpoints(mask: np.ndarray) -> np.ndarray:
    """Find endpoint coordinates of a one-pixel-wide skeleton."""
    skeleton = skeletonize(mask > 0)
    skeleton_uint8 = skeleton.astype(np.uint8)

    neighbor_kernel = np.ones((3, 3), dtype=np.uint8)

    neighbor_count = cv2.filter2D(
        skeleton_uint8,
        -1,
        neighbor_kernel,
        borderType=cv2.BORDER_CONSTANT,
    )

    endpoints = np.column_stack(
        np.where(
            skeleton
            & (neighbor_count == 2)
        )
    )

    if len(endpoints) == 0:
        endpoints = np.column_stack(
            np.where(skeleton)
        )

    return endpoints


def _bridge_components(
    components: list[np.ndarray],
    feature_map: np.ndarray,
    roi_mask: Optional[np.ndarray],
    maximum_gap: float = 14.0,
) -> list[np.ndarray]:
    """
    Conservatively connect nearby fragments when there is visible
    crack evidence between their endpoints.
    """
    if not components:
        return []

    parent = list(range(len(components)))
    accepted_bridges: list[tuple[int, int, tuple[int, int], tuple[int, int]]] = []

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]

        return index

    def union(index_a: int, index_b: int) -> None:
        root_a = find(index_a)
        root_b = find(index_b)

        if root_a != root_b:
            parent[root_b] = root_a

    for index_a in range(len(components)):
        endpoints_a = _find_skeleton_endpoints(components[index_a])

        if len(endpoints_a) == 0:
            continue

        for index_b in range(index_a + 1, len(components)):
            endpoints_b = _find_skeleton_endpoints(components[index_b])

            if len(endpoints_b) == 0:
                continue

            differences = (
                endpoints_a[:, None, :]
                - endpoints_b[None, :, :]
            ).astype(np.float32)

            distances = np.sqrt(
                np.sum(differences ** 2, axis=2)
            )

            endpoint_a_index, endpoint_b_index = np.unravel_index(
                np.argmin(distances),
                distances.shape,
            )

            distance = float(
                distances[
                    endpoint_a_index,
                    endpoint_b_index,
                ]
            )

            if distance > maximum_gap:
                continue

            row_a, column_a = endpoints_a[endpoint_a_index]
            row_b, column_b = endpoints_b[endpoint_b_index]

            point_a = (int(column_a), int(row_a))
            point_b = (int(column_b), int(row_b))

            line_mask = np.zeros(
                feature_map.shape,
                dtype=np.uint8,
            )

            cv2.line(
                line_mask,
                point_a,
                point_b,
                255,
                thickness=2,
            )

            line_pixels = line_mask > 0

            feature_support = float(
                feature_map[line_pixels].mean()
            )

            roi_support = 1.0

            if roi_mask is not None:
                roi_support = float(
                    roi_mask[line_pixels].mean()
                )

            if feature_support < 0.045:
                continue

            if roi_mask is not None and roi_support < 0.035:
                continue

            union(index_a, index_b)

            accepted_bridges.append(
                (
                    index_a,
                    index_b,
                    point_a,
                    point_b,
                )
            )

    groups: Dict[int, list[int]] = {}

    for index in range(len(components)):
        root = find(index)
        groups.setdefault(root, []).append(index)

    grouped_masks: list[np.ndarray] = []

    for group_indices in groups.values():
        grouped_mask = np.zeros_like(
            components[0],
            dtype=np.uint8,
        )

        for component_index in group_indices:
            grouped_mask = cv2.bitwise_or(
                grouped_mask,
                components[component_index],
            )

        group_index_set = set(group_indices)

        for index_a, index_b, point_a, point_b in accepted_bridges:
            if index_a in group_index_set and index_b in group_index_set:
                cv2.line(
                    grouped_mask,
                    point_a,
                    point_b,
                    255,
                    thickness=2,
                )

        grouped_masks.append(grouped_mask)

    return grouped_masks


def measure_crack(
    image_input: ImageInput,
    img_size: int = 224,
    roi_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Estimate crack length, average width, and area in pixels.

    This intentionally uses a practical capstone-level pipeline for
    clear and close-up images. It does not attempt engineering-grade
    physical measurement.
    """
    pil_image = _load_pil_image(image_input).resize(
        (img_size, img_size)
    )

    original_rgb = np.array(pil_image)

    original_bgr = cv2.cvtColor(
        original_rgb,
        cv2.COLOR_RGB2BGR,
    )

    grayscale = cv2.cvtColor(
        original_bgr,
        cv2.COLOR_BGR2GRAY,
    )

    normalized_roi: Optional[np.ndarray] = None

    if roi_mask is not None:
        normalized_roi = cv2.resize(
            np.asarray(roi_mask, dtype=np.float32),
            (img_size, img_size),
            interpolation=cv2.INTER_LINEAR,
        )

        normalized_roi = _normalize_map(normalized_roi)

        normalized_roi = cv2.GaussianBlur(
            normalized_roi,
            (0, 0),
            sigmaX=5,
            sigmaY=5,
        )

        normalized_roi = _normalize_map(normalized_roi)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    enhanced = clahe.apply(grayscale)

    denoised = cv2.bilateralFilter(
        enhanced,
        d=7,
        sigmaColor=45,
        sigmaSpace=45,
    )

    frangi_response = frangi(
        denoised.astype(np.float32) / 255.0,
        sigmas=range(1, 5),
        black_ridges=True,
    )

    frangi_map = _normalize_map(frangi_response)

    blackhat_small = cv2.morphologyEx(
        denoised,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (7, 7),
        ),
    )

    blackhat_medium = cv2.morphologyEx(
        denoised,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (13, 13),
        ),
    )

    blackhat_map = _normalize_map(
        np.maximum(
            blackhat_small,
            blackhat_medium,
        )
    )

    local_background = cv2.GaussianBlur(
        denoised,
        (0, 0),
        sigmaX=5,
        sigmaY=5,
    )

    dark_line_response = np.clip(
        local_background.astype(np.float32)
        - denoised.astype(np.float32),
        0,
        None,
    )

    dark_line_map = _normalize_map(
        dark_line_response
    )

    feature_map = (
        0.58 * frangi_map
        + 0.27 * blackhat_map
        + 0.15 * dark_line_map
    )

    feature_map = _normalize_map(feature_map)

    if normalized_roi is not None:
        roi_weight = (
            0.38
            + 0.62 * np.sqrt(normalized_roi)
        )

        feature_map = _normalize_map(
            feature_map * roi_weight
        )

    margin = max(5, img_size // 36)

    valid_region = np.zeros(
        (img_size, img_size),
        dtype=np.uint8,
    )

    valid_region[
        margin:img_size - margin,
        margin:img_size - margin,
    ] = 255

    valid_values = feature_map[
        valid_region > 0
    ]

    if valid_values.size == 0:
        threshold_value = 0.10
    else:
        percentile_threshold = float(
            np.percentile(
                valid_values,
                82,
            )
        )

        feature_uint8 = np.uint8(
            np.clip(
                feature_map * 255,
                0,
                255,
            )
        )

        center = feature_uint8[
            margin:img_size - margin,
            margin:img_size - margin,
        ]

        otsu_threshold, _ = cv2.threshold(
            center,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        otsu_threshold = float(
            otsu_threshold / 255.0
        )

        threshold_value = max(
            0.06,
            min(
                percentile_threshold,
                otsu_threshold * 0.88,
            ),
        )

    candidate_boolean = (
        feature_map >= threshold_value
    )

    if normalized_roi is not None:
        relaxed_threshold = max(
            0.045,
            threshold_value * 0.75,
        )

        candidate_boolean |= (
            (normalized_roi >= 0.14)
            & (feature_map >= relaxed_threshold)
        )

    candidate_mask = np.uint8(
        candidate_boolean
    ) * 255

    candidate_mask = cv2.bitwise_and(
        candidate_mask,
        valid_region,
    )

    candidate_mask = cv2.morphologyEx(
        candidate_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3),
        ),
        iterations=1,
    )

    components = _get_connected_components(
        candidate_mask,
        minimum_area=6,
    )

    if not components:
        return {
            "found": False,
            "reliable": False,
            "reason": "No crack-like contour was isolated.",
            "length_px": 0.0,
            "width_px": 0.0,
            "area_px": 0.0,
            "annotated_image": original_rgb,
            "binary_mask": candidate_mask,
            "feature_map": feature_map,
            "gray": grayscale,
        }

    grouped_components = _bridge_components(
        components=components,
        feature_map=feature_map,
        roi_mask=normalized_roi,
        maximum_gap=14.0,
    )

    candidates = grouped_components + components

    best_mask: Optional[np.ndarray] = None
    best_score = -1.0

    for candidate in candidates:
        component_pixels = candidate > 0
        area = float(component_pixels.sum())

        if area < 15:
            continue

        skeleton = skeletonize(component_pixels)
        length = float(skeleton.sum())

        if length < 18:
            continue

        average_width = area / max(length, 1.0)

        if average_width > 14:
            continue

        contours, _ = cv2.findContours(
            candidate,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            continue

        points = np.vstack(contours)
        _, _, bounding_width, bounding_height = cv2.boundingRect(points)

        if (
            bounding_width >= 0.92 * img_size
            and bounding_height >= 0.92 * img_size
        ):
            continue

        mean_feature = float(
            feature_map[component_pixels].mean()
        )

        if mean_feature < 0.05:
            continue

        dilated = cv2.dilate(
            candidate,
            np.ones((9, 9), dtype=np.uint8),
            iterations=1,
        )

        surrounding_ring = (
            (dilated > 0)
            & (~component_pixels)
        )

        if surrounding_ring.any():
            local_contrast = float(
                grayscale[surrounding_ring].mean()
                - grayscale[component_pixels].mean()
            )
        else:
            local_contrast = 0.0

        if local_contrast < 0.30:
            continue

        roi_mean = 0.5
        roi_peak = 0.5
        roi_support = 0.5

        if normalized_roi is not None:
            roi_values = normalized_roi[
                component_pixels
            ]

            roi_mean = float(
                roi_values.mean()
            )

            roi_peak = float(
                np.percentile(
                    roi_values,
                    85,
                )
            )

            roi_support = float(
                np.mean(
                    roi_values >= 0.25
                )
            )

        roi_score = (
            0.45 * roi_mean
            + 0.35 * roi_peak
            + 0.20 * roi_support
        )

        if (
            normalized_roi is not None
            and roi_score < 0.06
        ):
            continue

        width_penalty = 1.0 / (
            1.0
            + 0.12 * average_width
        )

        score = (
            (length ** 1.08)
            * (0.12 + mean_feature)
            * max(local_contrast, 0.30)
            * (0.35 + 1.65 * roi_score)
            * width_penalty
        )

        if score > best_score:
            best_score = score
            best_mask = candidate.copy()

    if best_mask is None:
        return {
            "found": False,
            "reliable": False,
            "reason": (
                "The image was classified as a crack, but the pixel "
                "measurement could not be estimated reliably. "
                "Capture a closer and clearer image."
            ),
            "length_px": 0.0,
            "width_px": 0.0,
            "area_px": 0.0,
            "annotated_image": original_rgb,
            "binary_mask": candidate_mask,
            "feature_map": feature_map,
            "gray": grayscale,
        }

    final_skeleton = skeletonize(
        best_mask > 0
    )

    crack_length = float(
        final_skeleton.sum()
    )

    crack_area = float(
        cv2.countNonZero(best_mask)
    )

    distance_transform = cv2.distanceTransform(
        best_mask,
        cv2.DIST_L2,
        5,
    )

    skeleton_distances = distance_transform[
        final_skeleton
    ]

    crack_width = (
        float(
            2.0
            * np.median(
                skeleton_distances
            )
        )
        if skeleton_distances.size > 0
        else 0.0
    )

    annotated_bgr = original_bgr.copy()

    final_contours, _ = cv2.findContours(
        best_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    cv2.drawContours(
        annotated_bgr,
        final_contours,
        -1,
        (0, 0, 255),
        2,
    )

    annotated_rgb = cv2.cvtColor(
        annotated_bgr,
        cv2.COLOR_BGR2RGB,
    )

    return {
        "found": True,
        "reliable": True,
        "reason": None,
        "length_px": round(crack_length, 2),
        "width_px": round(crack_width, 2),
        "area_px": round(crack_area, 2),
        "annotated_image": annotated_rgb,
        "binary_mask": best_mask,
        "feature_map": feature_map,
        "gray": grayscale,
    }


def generate_severity_report(
    image_input: ImageInput,
    model: nn.Module,
    class_names: list[str],
    device: Optional[Union[str, torch.device]] = None,
    img_size: int = 224,
    mean: Optional[list[float]] = None,
    std: Optional[list[float]] = None,
    verbose: bool = False,
) -> Tuple[
    Dict[str, Any],
    Dict[str, Any],
    Optional[Dict[str, Any]],
    Optional[Dict[str, Any]],
]:
    """
    Run the complete pipeline:

        prediction -> Grad-CAM -> optional pixel measurement -> report
    """
    prediction = predict_image(
        image_input=image_input,
        model=model,
        class_names=class_names,
        device=device,
        img_size=img_size,
        mean=mean,
        std=std,
    )

    report: Dict[str, Any] = {
        "prediction": prediction["prediction"],
        "confidence": prediction["confidence"],
        "probabilities": prediction["probabilities"],
        "recommendation": RECOMMENDATIONS.get(
            prediction["prediction"],
            "Inspect the image manually.",
        ),
        "measurement_limitation": MEASUREMENT_LIMITATION,
        "measurement_found": False,
        "measurement_reliable": False,
        "measurement_message": None,
        "length_px": None,
        "width_px": None,
        "area_px": None,
    }

    gradcam_result: Optional[Dict[str, Any]] = None
    measurement: Optional[Dict[str, Any]] = None

    if prediction["prediction"] in (
        "Minor Crack",
        "Major Crack",
    ):
        try:
            gradcam_result = generate_gradcam(
                image_input=image_input,
                model=model,
                class_names=class_names,
                device=device,
                img_size=img_size,
                mean=mean,
                std=std,
            )

            roi_mask = gradcam_result[
                "grayscale_cam"
            ]

        except Exception as error:
            gradcam_result = {
                "error": str(error),
            }

            roi_mask = None

        measurement = measure_crack(
            image_input=image_input,
            img_size=img_size,
            roi_mask=roi_mask,
        )

        report["measurement_found"] = bool(
            measurement["found"]
        )

        report["measurement_reliable"] = bool(
            measurement["reliable"]
        )

        report["measurement_message"] = (
            measurement["reason"]
        )

        if measurement["found"]:
            report["length_px"] = measurement[
                "length_px"
            ]

            report["width_px"] = measurement[
                "width_px"
            ]

            report["area_px"] = measurement[
                "area_px"
            ]

    if verbose:
        print("=" * 52)
        print("             CRACKCHECK SEVERITY REPORT")
        print("=" * 52)
        print(f"Prediction: {report['prediction']}")
        print(f"Confidence: {report['confidence'] * 100:.2f}%")

        if report["measurement_found"]:
            print(f"Length:     {report['length_px']} px")
            print(f"Width:      {report['width_px']} px")
            print(f"Area:       {report['area_px']} px²")
        elif report["prediction"] != "Normal":
            print(
                report["measurement_message"]
                or "Pixel measurement was not available."
            )

        print()
        print("Recommendation:")
        print(report["recommendation"])
        print()
        print(report["measurement_limitation"])
        print("=" * 52)

    return (
        report,
        prediction,
        measurement,
        gradcam_result,
    )


class CrackCheckModel:
    """
    Convenience wrapper for application or API integration.

    Example:
        engine = CrackCheckModel("crackcheck_final_model.pth")
        report, prediction, measurement, gradcam = engine.analyze("wall.jpg")
    """

    def __init__(
        self,
        bundle_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.device = get_device(device)

        self.model, self.bundle = load_final_model(
            bundle_path=bundle_path,
            device=self.device,
        )

        self.class_names: list[str] = self.bundle[
            "class_names"
        ]

        self.img_size: int = int(
            self.bundle.get(
                "img_size",
                224,
            )
        )

        self.mean: list[float] = list(
            self.bundle.get(
                "normalize_mean",
                IMAGENET_MEAN,
            )
        )

        self.std: list[float] = list(
            self.bundle.get(
                "normalize_std",
                IMAGENET_STD,
            )
        )

    def predict(
        self,
        image_input: ImageInput,
    ) -> Dict[str, Any]:
        return predict_image(
            image_input=image_input,
            model=self.model,
            class_names=self.class_names,
            device=self.device,
            img_size=self.img_size,
            mean=self.mean,
            std=self.std,
        )

    def gradcam(
        self,
        image_input: ImageInput,
    ) -> Dict[str, Any]:
        return generate_gradcam(
            image_input=image_input,
            model=self.model,
            class_names=self.class_names,
            device=self.device,
            img_size=self.img_size,
            mean=self.mean,
            std=self.std,
        )

    def analyze(
        self,
        image_input: ImageInput,
        verbose: bool = False,
    ) -> Tuple[
        Dict[str, Any],
        Dict[str, Any],
        Optional[Dict[str, Any]],
        Optional[Dict[str, Any]],
    ]:
        return generate_severity_report(
            image_input=image_input,
            model=self.model,
            class_names=self.class_names,
            device=self.device,
            img_size=self.img_size,
            mean=self.mean,
            std=self.std,
            verbose=verbose,
        )
