import os
import random

# 强行注入镜像源，解决 HuggingFace 下载超时问题
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import cv2
import glob
import torch
import traceback
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch.nn.functional as F

from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

# ================= 核心路径与配置 =================
BASE_DATA_DIR = "/home/mmsys/disk/MCL/LLaVA-main/data/MSRS/test"

MODALITIES = ["vi", "ir"]
MSRS_CLASSES = ['car', 'person', 'bike', 'curve', 'car stop', 'guardrail', 'color cone', 'bump']

# [核心修改]：连续提取 15 到 21 层的所有特征
TARGET_LAYERS = list(range(15, 22))  # 生成 [15, 16, 17, 18, 19, 20, 21]

# 随机抽取的数量
SAMPLE_NUM = 5

SFMB_PROMPT_TEMPLATE = """Does the image have a '{target}'? Answer yes or no to this question.
If no, just say 'No.'
If yes, the answer MUST be exactly three sentences following this strict structure:
The first sentence is 'Yes, it contains a {target}.'
The second sentence describes the visual appearance of the foreground {target}.
The third sentence explicitly describes the background environmental distractors (such as shadows, thermal noises, rocks, or background clutter)."""


# ================= 辅助函数 =================

def render_and_save_heatmap(tgt_feat, base_img_feats, orig_w, orig_h, orig_img, save_path):
    sim = F.cosine_similarity(tgt_feat, base_img_feats, dim=-1)
    sim_map = sim.view(24, 24).cpu().numpy()

    sim_map = np.maximum(sim_map, 0)
    if sim_map.max() > 0:
        sim_map = (sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8)
    sim_map = np.uint8(sim_map * 255)

    heatmap = cv2.resize(sim_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    orig_img_cv = cv2.cvtColor(np.array(orig_img), cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(orig_img_cv, 0.5, heatmap_color, 0.5, 0)
    cv2.imwrite(save_path, overlay)


def generate_and_save_text(target_class, image_tensor, orig_w, orig_h, model, tokenizer, base_dir, img_name):
    raw_prompt = SFMB_PROMPT_TEMPLATE.format(target=target_class)

    conv = conv_templates["mistral_instruct"].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + raw_prompt)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            pad_token_id=tokenizer.eos_token_id,
            images=image_tensor.unsqueeze(0),
            image_sizes=[(orig_w, orig_h)],
            do_sample=False, temperature=0, max_new_tokens=150
        )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    split_marker = "or background clutter)."

    if split_marker in full_text:
        text_output = full_text.split(split_marker)[-1].strip()
    else:
        if output_ids.shape[1] > input_ids.shape[1]:
            text_output = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
        else:
            text_output = full_text

    text_dir = os.path.join(base_dir, target_class, "texts")
    os.makedirs(text_dir, exist_ok=True)
    text_save_path = os.path.join(text_dir, f"{img_name}.txt")

    with open(text_save_path, "w", encoding="utf-8") as f:
        if len(text_output) == 0:
            f.write(f"[Model Generation Empty]")
        else:
            f.write(text_output)

    del output_ids, input_ids, attention_mask
    torch.cuda.empty_cache()


def extract_features_for_class(target_class, image_tensor, orig_w, orig_h, orig_img, model, tokenizer, base_dir,
                               img_name):
    prompt = f"Does the image have a '{target_class}'? Answer yes or no. If yes, it contains a {target_class}."
    prompt = DEFAULT_IMAGE_TOKEN + "\n" + prompt

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
    img_start_idx = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero()[0].item()

    tgt_token_id = tokenizer(target_class, add_special_tokens=False).input_ids[-1]
    matching_indices = (input_ids[0] == tgt_token_id).nonzero()
    if len(matching_indices) == 0:
        return
    tgt_idx_in_prompt = matching_indices[-1].item()

    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            images=image_tensor.unsqueeze(0),
            image_sizes=[(orig_w, orig_h)],
            output_hidden_states=True,
            return_dict=True
        )

    hidden_states = outputs.hidden_states
    total_seq_len = hidden_states[0].shape[1]
    prompt_len = input_ids.shape[1]

    N_img = total_seq_len - prompt_len + 1
    new_tgt_idx = tgt_idx_in_prompt + N_img - 1 if tgt_idx_in_prompt > img_start_idx else tgt_idx_in_prompt

    for layer_idx in TARGET_LAYERS:
        layer_feats = hidden_states[layer_idx][0]
        tgt_feat = layer_feats[new_tgt_idx].unsqueeze(0)
        base_img_feats = layer_feats[img_start_idx: img_start_idx + 576]

        class_layer_dir = os.path.join(base_dir, target_class, f"layer_{layer_idx}")
        os.makedirs(class_layer_dir, exist_ok=True)
        save_path = os.path.join(class_layer_dir, f"{img_name}.png")

        render_and_save_heatmap(tgt_feat, base_img_feats, orig_w, orig_h, orig_img, save_path)

    del outputs, hidden_states, layer_feats
    torch.cuda.empty_cache()


def process_images_for_modality(modality, sampled_ids, model, tokenizer, image_processor):
    in_dir = os.path.join(BASE_DATA_DIR, modality)
    out_dir = os.path.join(BASE_DATA_DIR, f"sample_5_heatmaps_{modality}")

    print(f"\n[{modality.upper()} 模态] 开始处理抽样的 {len(sampled_ids)} 张图像...")

    for img_id in tqdm(sampled_ids, desc=f"处理 {modality.upper()} 图像"):
        img_path = os.path.join(in_dir, f"{img_id}.png")
        if not os.path.exists(img_path):
            img_path = os.path.join(in_dir, f"{img_id}.jpg")

        image = Image.open(img_path).convert('RGB')
        orig_w, orig_h = image.size

        image_tensor = process_images([image], image_processor, model.config)[0].half().cuda()

        # --- Targeted 提取 ---
        targeted_base_dir = os.path.join(out_dir, "Targeted_MSRS")
        for cls_name in MSRS_CLASSES:
            try:
                generate_and_save_text(cls_name, image_tensor, orig_w, orig_h, model, tokenizer, targeted_base_dir,
                                       img_id)
                extract_features_for_class(cls_name, image_tensor, orig_w, orig_h, image, model, tokenizer,
                                           targeted_base_dir, img_id)
            except Exception as e:
                pass

        # --- Panoptic 探索 ---
        panoptic_base_dir = os.path.join(out_dir, "Panoptic_Auto")

        raw_discovery = "List all distinct foreground objects and background elements in this image, separated by commas."
        conv = conv_templates["mistral_instruct"].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + raw_discovery)
        conv.append_message(conv.roles[1], None)
        discovery_prompt = conv.get_prompt()

        input_ids_gen = tokenizer_image_token(discovery_prompt, tokenizer, IMAGE_TOKEN_INDEX,
                                              return_tensors='pt').unsqueeze(0).cuda()
        attention_mask = torch.ones_like(input_ids_gen)

        try:
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids_gen,
                    attention_mask=attention_mask,
                    pad_token_id=tokenizer.eos_token_id,
                    images=image_tensor.unsqueeze(0),
                    image_sizes=[(orig_w, orig_h)],
                    do_sample=False, temperature=0, max_new_tokens=30
                )

            full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
            split_marker = "separated by commas."

            if split_marker in full_text:
                raw_output = full_text.split(split_marker)[-1].strip()
            else:
                if output_ids.shape[1] > input_ids_gen.shape[1]:
                    raw_output = tokenizer.decode(output_ids[0, input_ids_gen.shape[1]:],
                                                  skip_special_tokens=True).strip()
                else:
                    raw_output = full_text

            discovered_items = [item.strip().strip('.') for item in raw_output.split(',')]

            for item in discovered_items:
                if len(item) < 2: continue
                generate_and_save_text(item, image_tensor, orig_w, orig_h, model, tokenizer, panoptic_base_dir, img_id)
                extract_features_for_class(item, image_tensor, orig_w, orig_h, image, model, tokenizer,
                                           panoptic_base_dir, img_id)

        except Exception as e:
            pass

        del image_tensor
        torch.cuda.empty_cache()


def get_aligned_sample_ids():
    vi_dir = os.path.join(BASE_DATA_DIR, "vi")
    ir_dir = os.path.join(BASE_DATA_DIR, "ir")

    vi_files = {os.path.basename(f).split('.')[0] for f in glob.glob(os.path.join(vi_dir, "*.*")) if
                f.endswith(('.png', '.jpg'))}
    ir_files = {os.path.basename(f).split('.')[0] for f in glob.glob(os.path.join(ir_dir, "*.*")) if
                f.endswith(('.png', '.jpg'))}

    common_files = list(vi_files.intersection(ir_files))
    if len(common_files) == 0:
        raise ValueError(f"未找到 vi 和 ir 文件夹中共同存在的图像！请检查路径 {BASE_DATA_DIR}")

    sampled_ids = random.sample(common_files, min(SAMPLE_NUM, len(common_files)))
    return sorted(sampled_ids)


def main():
    print(">>> 正在随机抽取 5 张双模态对齐的图像...")
    sampled_ids = get_aligned_sample_ids()
    print(f"✅ 抽取的图像 ID 列表: {sampled_ids}")

    print("\n>>> 正在加载 4-bit 模型 (LLaVA-v1.6-Mistral-7B) ...")
    model_path = "models/llava-v1.6-mistral-7b"
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=model_path, model_base=None, model_name="llava-v1.6-mistral-7b", load_4bit=True
    )

    model.eval()
    model.config.output_hidden_states = True
    model.config.return_dict = True

    for modality in MODALITIES:
        process_images_for_modality(modality, sampled_ids, model, tokenizer, image_processor)

    print(
        f"\n✅ 5张图抽样测试大功告成！\n请前往 {BASE_DATA_DIR}/sample_5_heatmaps_vi (及 ir) 查看 15-21 层的逐层热力图对比。")


if __name__ == "__main__":
    main()
