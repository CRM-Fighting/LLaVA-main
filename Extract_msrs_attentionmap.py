import glob
import os
import random
import sys

# 强行注入镜像源，解决 HuggingFace 下载超时问题
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# ================== 核心拦截：解决 torch.hub 连不上 GitHub 的网络问题 ==================
original_hub_load = torch.hub.load


def patched_hub_load(repo_or_dir, model, *args, **kwargs):
    if repo_or_dir == "facebookresearch/dinov2":
        # 你的服务器上一次已经成功下载过的缓存目录
        local_dir = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
        if os.path.exists(local_dir):
            print(f"[拦截提示] 检测到本地缓存，强制从本地断网加载 DINOv2: {local_dir}")
            # 强制使用 local 模式，彻底跳过 GitHub 验证请求
            kwargs['source'] = 'local'
            return original_hub_load(local_dir, model, *args, **kwargs)
    return original_hub_load(repo_or_dir, model, *args, **kwargs)


torch.hub.load = patched_hub_load
# ==============================================================================

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model

# =================================================================
# ⚙️ 全局绝对路径与运行配置区 (方便右键直接运行修改)
# =================================================================

# 1. 数据集路径配置 (绝对路径)
VI_DIR = "/home/mmsys/disk/MCL/LLaVA-main/data/MFNet/test/vi"
IR_DIR = "/home/mmsys/disk/MCL/LLaVA-main/data/MFNet/test/ir"
OUT_DIR = "/home/mmsys/disk/MCL/LLaVA-main/data/MFNet/test/Fusion_Results"

# 2. 模型路径配置 (绝对路径)NA
LLAVA_MODEL_PATH = "/home/mmsys/disk/MCL/LLaVA-main/models/llava-v1.6-mistral-7b"
ANYTHERMAL_REPO_PATH = "/home/mmsys/disk/MCL/LLaVA-main/AnyThermal-main"
ANYTHERMAL_CKPT_PATH = "/home/mmsys/disk/MCL/LLaVA-main/pretrained_checkpoints/backbone/AnyThermal_full/model20.pth"

# 3. 运行参数配置
SAMPLE_NUM = 5  # 随机抽取的图像对数量，设为 0 表示处理所有图像
RANDOM_SEED = 42  # 随机种子，保证每次抽取的图一样
DEVICE = "cuda"  # 运行设备
ANYTHERMAL_DEVICE = "cuda"
LOAD_4BIT = True  # LLaVA 是否使用 4-bit 量化加载 (极大节省显存)
SAVE_GATE = True  # 是否保存融合过程中的门控(权重)图

# 4. 任务参数配置
TARGET_CLASSES = [
    "car", "person", "bike", "curve",
    "car stop", "guardrail", "color cone", "bump"
]
TARGET_LAYERS = list(range(15, 22))  # 要提取的 LLaVA 注意力层：15 到 21 层

# =================================================================


SFMB_PROMPT_TEMPLATE = """Does the image have a '{target}'? Answer yes or no to this question.
If no, just say 'No.'
If yes, the answer MUST be exactly three sentences following this strict structure:
The first sentence is 'Yes, it contains a {target}.'
The second sentence describes the visual appearance of the foreground {target}.
The third sentence explicitly describes the background environmental distractors (such as shadows, thermal noises, rocks, or background clutter)."""


# ================= 传统图像处理与频域算子 =================

def robust_norm(x, low=1.0, high=99.0):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, [low, high])
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0.0, 1.0)


def gradient_map(x):
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
    return robust_norm(np.sqrt(gx * gx + gy * gy))


def local_contrast(x, ksize=15):
    if ksize % 2 == 0:
        ksize += 1
    blur = cv2.GaussianBlur(x, (ksize, ksize), 0)
    return robust_norm(np.abs(x - blur))


def guided_filter_gray(guide, src, radius=8, eps=1e-3):
    ksize = (radius, radius)
    mean_g = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_s = cv2.boxFilter(src, cv2.CV_32F, ksize)
    corr_g = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    corr_gs = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)

    var_g = corr_g - mean_g * mean_g
    cov_gs = corr_gs - mean_g * mean_s

    a = cov_gs / (var_g + eps)
    b = mean_s - a * mean_g

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * guide + mean_b


def max_abs_select(a, b, weight_b):
    choose_b = np.abs(weight_b * b) > np.abs(a)
    return np.where(choose_b, weight_b * b, a)


# ================= AnyThermal 红外特征提取器 =================

class AnyThermalSaliency:
    def __init__(self, device="cuda", repo_path=None, checkpoint_path=None):
        self.device = torch.device(device)
        self.backend = None
        self.processor = None
        self.model = None

        if repo_path and checkpoint_path:
            self._load_repo_backend(repo_path, checkpoint_path)
        else:
            raise ValueError("Must provide AnyThermal repo path and checkpoint path.")

    def _load_repo_backend(self, repo_path, checkpoint_path):
        sys.path.insert(0, repo_path)

        # 强行拦截缺失的无用子模块 salad
        from unittest.mock import MagicMock
        sys.modules['baselines.VPR.salad'] = MagicMock()
        sys.modules['baselines.VPR.salad.models'] = MagicMock()
        sys.modules['baselines.VPR.salad.models.helper'] = MagicMock()

        from custom_models.dinov2_vpr_model import MMDistillDINOv2FeatureExtractor

        self.model = MMDistillDINOv2FeatureExtractor(
            modality="thr",
            model_type="dinov2_vitb14",
            backbone_path=checkpoint_path or "",
            layer_to_hook="final",
            proj_head="",
        )

        try:
            self.model.model.eval()
        except:
            pass

        self.backend = "repo"

    def _tensor_from_ir(self, ir_float):
        ir_u8 = np.clip(ir_float * 255.0, 0, 255).astype(np.uint8)
        ir_rgb = np.repeat(ir_u8[:, :, None], 3, axis=2)
        tensor = torch.from_numpy(ir_rgb).permute(2, 0, 1).float() / 255.0
        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def __call__(self, ir_float, out_hw):
        if self.model is None:
            return np.zeros(out_hw, dtype=np.float32)

        tensor = self._tensor_from_ir(ir_float)
        patch_tokens = self.model.forward(tensor, mode="patch")

        patch_tokens = F.normalize(patch_tokens.float(), dim=-1)
        center = patch_tokens.mean(dim=1, keepdim=True)
        sal = 1.0 - (patch_tokens * center).sum(dim=-1)

        batch, num_tokens = sal.shape
        side = int(num_tokens ** 0.5)
        usable = side * side
        sal = sal[:, :usable].reshape(batch, 1, side, side)
        sal = F.interpolate(sal, size=out_hw, mode="bilinear", align_corners=False)
        return robust_norm(sal[0, 0].detach().cpu().numpy())


# ================= 像素级融合核心工厂 =================

def fuse_rgb_ir_for_llava(
    vi_image,
    ir_image,
    anythermal,
    anythermal_weight=0.5,
    ir_saliency_weight=0.3,
    ir_gradient_weight=0.2,
    visible_detail_weight=0.75,
    infrared_detail_weight=0.45,
    guide_radius=8,
    guide_eps=1e-3,
):
    vi = np.array(vi_image.convert("RGB")).astype(np.float32) / 255.0
    h, w = vi.shape[:2]

    ir = np.array(ir_image.convert("L")).astype(np.float32)
    ir = robust_norm(ir)
    ir = cv2.resize(ir, (w, h), interpolation=cv2.INTER_LINEAR)

    ycrcb = cv2.cvtColor((vi * 255.0).astype(np.uint8), cv2.COLOR_RGB2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32) / 255.0
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]

    s_at = anythermal(ir, (h, w)) if anythermal is not None else np.zeros((h, w), dtype=np.float32)
    s_ir = local_contrast(ir)
    g_ir = gradient_map(ir)

    w_ir = (
        anythermal_weight * s_at
        + ir_saliency_weight * s_ir
        + ir_gradient_weight * g_ir
    )
    w_ir = robust_norm(w_ir)
    w_ir = guided_filter_gray(y, w_ir, radius=guide_radius, eps=guide_eps)
    w_ir = np.clip(w_ir, 0.0, 1.0)

    bv = guided_filter_gray(y, y, radius=16, eps=guide_eps)
    bi = guided_filter_gray(ir, ir, radius=16, eps=guide_eps)
    dv = y - bv
    di = ir - bi

    bf = w_ir * bi + (1.0 - w_ir) * bv
    df = max_abs_select(visible_detail_weight * dv, infrared_detail_weight * di, w_ir)
    yf = np.clip(bf + df, 0.0, 1.0)

    out_ycrcb = np.stack([(yf * 255.0).astype(np.uint8), cr, cb], axis=-1)
    fused = cv2.cvtColor(out_ycrcb, cv2.COLOR_YCrCb2RGB)

    # 融合图，融合权重门控图
    return Image.fromarray(fused), Image.fromarray((w_ir * 255.0).astype(np.uint8))


# ================= LLaVA 热力图渲染与文本生成 =================

def render_and_save_heatmap(tgt_feat, base_img_feats, orig_w, orig_h, orig_img, save_path):
    num_tokens = base_img_feats.shape[0]
    side = int(num_tokens ** 0.5)
    usable = side * side
    if usable == 0:
        return

    sim = F.cosine_similarity(tgt_feat, base_img_feats[:usable], dim=-1)
    sim_map = sim.view(side, side).float().cpu().numpy()
    sim_map = np.maximum(sim_map, 0.0)

    if sim_map.max() > sim_map.min():
        sim_map = (sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8)

    sim_map = np.uint8(sim_map * 255)
    heatmap = cv2.resize(sim_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    orig_img_cv = cv2.cvtColor(np.array(orig_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(orig_img_cv, 0.5, heatmap_color, 0.5, 0)
    cv2.imwrite(save_path, overlay)


def build_prompt(target_class):
    prompt = f"Does the image have a '{target_class}'? Answer yes or no. If yes, it contains a {target_class}."
    return DEFAULT_IMAGE_TOKEN + "\n" + prompt


def find_target_span(input_ids, tokenizer, target_class):
    target_ids = tokenizer(target_class, add_special_tokens=False).input_ids
    if not target_ids:
        return None

    ids = input_ids[0].tolist()
    matches = []
    for start in range(0, len(ids) - len(target_ids) + 1):
        if ids[start: start + len(target_ids)] == target_ids:
            matches.append((start, start + len(target_ids)))
    if matches:
        return matches[-1]

    last_id = target_ids[-1]
    matching_indices = (input_ids[0] == last_id).nonzero()
    if len(matching_indices) == 0:
        return None
    idx = matching_indices[-1].item()
    return (idx, idx + 1)


def generate_and_save_text(target_class, image_tensor, orig_w, orig_h, model, tokenizer, base_dir, img_name):
    raw_prompt = SFMB_PROMPT_TEMPLATE.format(target=target_class)
    conv = conv_templates["mistral_instruct"].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + raw_prompt)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()
    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            pad_token_id=tokenizer.eos_token_id,
            images=image_tensor.unsqueeze(0),
            image_sizes=[(orig_w, orig_h)],
            do_sample=False,
            temperature=0,
            max_new_tokens=150,
        )

    if output_ids.shape[1] > input_ids.shape[1]:
        text_output = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
    else:
        text_output = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    text_dir = os.path.join(base_dir, target_class, "texts")
    os.makedirs(text_dir, exist_ok=True)
    with open(os.path.join(text_dir, f"{img_name}.txt"), "w", encoding="utf-8") as f:
        f.write(text_output if text_output else "[Model Generation Empty]")

    del output_ids, input_ids, attention_mask
    torch.cuda.empty_cache()


def extract_features_for_class(
    target_class,
    image_tensor,
    orig_w,
    orig_h,
    orig_img,
    model,
    tokenizer,
    base_dir,
    img_name,
    target_layers,
):
    prompt = build_prompt(target_class)
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()
    img_start_idx = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero()[0].item()
    target_span = find_target_span(input_ids, tokenizer, target_class)
    if target_span is None:
        return

    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            images=image_tensor.unsqueeze(0),
            image_sizes=[(orig_w, orig_h)],
            output_hidden_states=True,
            return_dict=True,
        )

    hidden_states = outputs.hidden_states
    total_seq_len = hidden_states[0].shape[1]
    prompt_len = input_ids.shape[1]
    num_image_tokens = total_seq_len - prompt_len + 1

    tgt_start, tgt_end = target_span
    if tgt_start > img_start_idx:
        tgt_start = tgt_start + num_image_tokens - 1
        tgt_end = tgt_end + num_image_tokens - 1

    for layer_idx in target_layers:
        layer_feats = hidden_states[layer_idx][0]
        tgt_feat = layer_feats[tgt_start:tgt_end].mean(dim=0, keepdim=True)
        base_img_feats = layer_feats[img_start_idx: img_start_idx + 576]

        class_layer_dir = os.path.join(base_dir, target_class, f"layer_{layer_idx}")
        os.makedirs(class_layer_dir, exist_ok=True)
        save_path = os.path.join(class_layer_dir, f"{img_name}.png")
        render_and_save_heatmap(tgt_feat, base_img_feats, orig_w, orig_h, orig_img, save_path)

    del outputs, hidden_states
    torch.cuda.empty_cache()


# ================= 数据读取辅助 =================

def common_image_ids(vi_dir, ir_dir, sample_num, seed):
    vi_files = {
        os.path.splitext(os.path.basename(f))[0]
        for f in glob.glob(os.path.join(vi_dir, "*.*"))
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    }
    ir_files = {
        os.path.splitext(os.path.basename(f))[0]
        for f in glob.glob(os.path.join(ir_dir, "*.*"))
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    }
    ids = sorted(vi_files.intersection(ir_files))
    if not ids:
        raise ValueError(f"未在以下两个文件夹找到对齐的图像:\n{vi_dir}\n{ir_dir}")
    if sample_num and sample_num > 0 and sample_num < len(ids):
        rng = random.Random(seed)
        ids = sorted(rng.sample(ids, sample_num))
    return ids


def resolve_image_path(directory, image_id):
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        path = os.path.join(directory, image_id + ext)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Cannot find image {image_id} in {directory}")


# ================= 主控制流 =================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(">>> 正在加载 AnyThermal 红外特征提取器 (冻结参数, 保证免训练)...")
    anythermal = AnyThermalSaliency(
        device=ANYTHERMAL_DEVICE,
        repo_path=ANYTHERMAL_REPO_PATH,
        checkpoint_path=ANYTHERMAL_CKPT_PATH,
    )

    print("\n>>> 正在加载 LLaVA 大模型...")
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=LLAVA_MODEL_PATH,
        model_base=None,
        model_name="llava-v1.6-mistral-7b",
        load_4bit=LOAD_4BIT,
    )
    model.eval()
    model.config.output_hidden_states = True
    model.config.return_dict = True

    print("\n>>> 正在扫描并匹配 RGB-T 图像对...")
    image_ids = common_image_ids(VI_DIR, IR_DIR, SAMPLE_NUM, RANDOM_SEED)
    print(f"✅ 匹配到待处理图像 {len(image_ids)} 对。")

    # 强制创建保存融合图像和权重的文件夹
    fused_dir = os.path.join(OUT_DIR, "fused_images")
    os.makedirs(fused_dir, exist_ok=True)

    gate_dir = os.path.join(OUT_DIR, "thermal_gates")
    if SAVE_GATE:
        os.makedirs(gate_dir, exist_ok=True)

    result_dir = os.path.join(OUT_DIR, "Targeted_MSRS_Fused")

    for image_id in tqdm(image_ids, desc="Processing RGB-T pairs"):
        vi_path = resolve_image_path(VI_DIR, image_id)
        ir_path = resolve_image_path(IR_DIR, image_id)

        vi_image = Image.open(vi_path).convert("RGB")
        ir_image = Image.open(ir_path).convert("L")

        # 核心：获取像素级融合图像和门控权重图
        fused_image, gate_image = fuse_rgb_ir_for_llava(vi_image, ir_image, anythermal)
        orig_w, orig_h = fused_image.size

        # 强制将融合后的 RGB-IR 图像保存落盘
        fused_image.save(os.path.join(fused_dir, f"{image_id}.png"))

        if SAVE_GATE:
            gate_image.save(os.path.join(gate_dir, f"{image_id}.png"))

        # 将融合图像送入 LLaVA 的视觉处理器
        image_tensor = process_images([fused_image], image_processor, model.config)[0].half().cuda()

        for cls_name in TARGET_CLASSES:
            try:
                # 文本推理
                generate_and_save_text(cls_name, image_tensor, orig_w, orig_h, model, tokenizer, result_dir, image_id)
                # 提取不同层次的注意力并渲染
                extract_features_for_class(
                    cls_name,
                    image_tensor,
                    orig_w,
                    orig_h,
                    fused_image,
                    model,
                    tokenizer,
                    result_dir,
                    image_id,
                    TARGET_LAYERS,
                )
            except Exception as exc:
                print(f"[WARN] {image_id} / {cls_name}: {exc}")

        del image_tensor
        torch.cuda.empty_cache()

    print(f"\n✅ 任务完成！")
    print(f"👉 融合图像已保存至: {fused_dir}")
    print(f"👉 文本与注意力热力图已保存至: {result_dir}")


if __name__ == "__main__":
    main()
