#!/usr/bin/env python
# coding: utf-8

# In[1]:


# https://platform.openai.com/api-keys
# pip install -q -U google-genai
# https://aistudio.google.com/api-keys
# https://aistudio.google.com/app/usage




# model="gemini-2.5-flash-lite"
# model="gemini-2.0-flash", ***********
# model="Gemini 2.5 Pro",
# model="gemini-3-flash-preview",


# # Model Selection

# In[2]:


API_KEY = "AIzaSyAUayfOQtShhvCxhh9vJ7VfS9tm7fFLc4I"
GEMINI_MODEL = "gemini-2.5-flash"  # make sure this matches your dashboard
RPM_LIMIT = 4                      # set to your actual limit (e.g. 5 if allowed)


# # Source

# In[ ]:


from pathlib import Path
import os
from time import sleep


data_source = Path(
    r'C:\Users\kec994\OneDrive - The University of Texas-Rio Grande Valley\PhD\Data_Source'
)


train_time = {} # Data from time decorator
fruits_train = os.path.join(data_source , 'Fruits_Gemini' , 'train')
fruits_test   = os.path.join(data_source , 'Fruits_Gemini' , 'test')
fruits_val   = os.path.join(data_source , 'Fruits_Gemini' , 'val')



fruits_train = Path(fruits_train).resolve()
fruits_test = Path(fruits_test).resolve()
fruits_val   = Path(fruits_val).resolve()

train_dir_default = fruits_train
test_dir_default = fruits_test
val_dir_default = fruits_val


# In[ ]:





# # Initial Setup ==============

# In[17]:


SINGLE_IMAGE = False
Multi_IMAGE = True
SINGLE_IMAGE_LOCAL = False

CHUNK_INDEX_CONTINUE = 0
CHUNK_INDEX_END = CHUNK_INDEX_CONTINUE+1
n_images_per_cluster =  13 #60  #16



folder_path = fruits_val


# In[ ]:





# # Gemini API

# In[5]:


import os
from google import genai
from google.genai import types
from PIL import Image
import re




# 1. Setup Configuration
#API_KEY = ""
client = genai.Client(api_key=API_KEY)

for model in client.models.list():
    print(model.name)


# # Annotate Images

# ## Single Image ====================

# In[6]:


import os
import time
import random
from PIL import Image
from google.genai import types  # make sure your SDK matches this import

# ==============================
# CONFIGURATION
# ==============================


MIN_INTERVAL = 60.0 / RPM_LIMIT    # seconds between requests

_last_call = 0.0


# ==============================
# RATE LIMITER
# ==============================

def throttle():
    global _last_call
    now = time.time()
    wait = MIN_INTERVAL - (now - _last_call)
    if wait > 0:
        time.sleep(wait + random.uniform(0.2, 0.8))  # small jitter
    _last_call = time.time()


# ==============================
# RETRY WRAPPER
# ==============================

def generate_with_retry(call_fn, max_retries=6):
    for attempt in range(max_retries):
        try:
            return call_fn()
        except Exception as e:
            msg = str(e)

            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                sleep_s = min(60, (2 ** attempt) * 10) + random.uniform(0.5, 2.0)
                print(f"[Retry {attempt+1}] Rate limit hit. Sleeping {sleep_s:.1f}s")
                time.sleep(sleep_s)
                continue

            raise

    raise RuntimeError("Max retries exceeded due to repeated 429 errors.")


# ==============================
# MAIN ANNOTATION FUNCTION
# ==============================

def generate_annotation(image_path, output_xml_path, prnt=True):
    # Get original image dimensions
    with Image.open(image_path) as img:
        width, height = img.size

    system_prompt = f"""
You are a professional image annotator. Your task is to detect objects in the provided image
and return a valid Pascal VOC XML annotation.
- Use the filename: {os.path.basename(image_path)}
- Use the width: {width} and height: {height}
- Provide bounding boxes in [xmin, ymin, xmax, ymax] format scaled to the original size.
- Return ONLY the XML code, no markdown backticks or explanations.
""".strip()

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    def do_call():
        throttle()  # enforce RPM on every attempt

        return client.models.generate_content(
            model=GEMINI_MODEL,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0
            ),
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                "Annotate all visible objects in this image using the requested XML format."
            ]
        )

    response = generate_with_retry(do_call)

    if not response or not response.text:
        raise RuntimeError("Empty response from Gemini.")

    xml_content = response.text.strip()

    # Remove accidental markdown wrapping
    if xml_content.startswith("```"):
        xml_content = xml_content.replace("```xml", "").replace("```", "").strip()

    with open(output_xml_path, "w", encoding="utf-8") as xml_file:
        xml_file.write(xml_content)

    if prnt:
        print(f"Annotation saved to: {output_xml_path}")






def generate_annotation_v0(image_path, output_xml_path, prnt = True):
    # Load the image to get dimensions
    with Image.open(image_path) as img:
        width, height = img.size

    # Define the System Instruction
    system_prompt = f"""
    You are a professional image annotator. Your task is to detect objects in the provided image 
    and return a valid Pascal VOC XML annotation. 
    - Use the filename: {os.path.basename(image_path)}
    - Use the width: {width} and height: {height}
    - Provide bounding boxes in [xmin, ymin, xmax, ymax] format scaled to the original size.
    - Return ONLY the XML code, no markdown backticks or explanations.
    """

    # Prepare the image for the API
    with open(image_path, "rb") as f:
        image_bytes = f.read()


    # 2. Send request to Gemini
    response = client.models.generate_content(
        model=GEMINI_MODEL,  # <--- Use 2.5 Flash for 2026
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0
        ),
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            "Annotate all visible objects in this image using the requested XML format."
        ]
    )

    # 3. Clean and Save the response
    xml_content = response.text.strip()
    # Remove markdown formatting if the model accidentally includes it
    if xml_content.startswith("```xml"):
        xml_content = xml_content.replace("```xml", "").replace("```", "").strip()

    with open(output_xml_path, "w") as xml_file:
        xml_file.write(xml_content)
    if prnt:
        print(f"Annotation saved to: {output_xml_path}")


# Example Usage
if SINGLE_IMAGE and False:
    img_file = os.path.join(fruits_train,"apple_1.jpg") # Make sure this exists
    out_xml = "apple_1.xml"
    generate_annotation(img_file, out_xml)


# ## Get my file names

# In[7]:


import os

folder_path = fruits_train
extension = '.jpg'

# List all files that end with the extension
file_list = [f for f in os.listdir(folder_path) if f.endswith(extension)]

print(file_list)


# ### Build xml annotation files

# In[8]:


if SINGLE_IMAGE:
    folder_path = fruits_train
    extension = '.jpg'

    # List all files that end with the extension
    file_list = [f for f in os.listdir(folder_path) if f.endswith(extension)]


# In[9]:


import os

# Assumes you already defined:
# - file_list (list of .jpg filenames)
# - folder_path
# - generate_annotation(img_file, out_xml, prnt=False)
# - SINGLE_IMAGE, CHUNK_INDEX_CONTINUE, CHUNK_INDEX_END

if SINGLE_IMAGE:
    print(f"Total files: {len(file_list)}")
    print(f"Processing index range: [{CHUNK_INDEX_CONTINUE}, {CHUNK_INDEX_END})")

    for index, image_name in enumerate(file_list):
        if index < CHUNK_INDEX_CONTINUE:
            continue
        if index >= CHUNK_INDEX_END:
            break

        img_file = os.path.join(folder_path, image_name)
        out_xml = os.path.splitext(img_file)[0] + ".xml"

        try:
            generate_annotation(img_file, out_xml, prnt=False)
        except Exception as e:
            # Log and continue (don’t kill the whole run)
            print(f"[ERROR] index={index} file={img_file} -> {e}")
            continue

        # Progress print every 20 files (and also at the start index)
        if (index % 20 == 0) or (index == CHUNK_INDEX_CONTINUE):
            print(f"[OK] {index}: {out_xml}")


# ## Multiple images ========================

# In[10]:


import os
import time
import random
from PIL import Image
from google.genai import types

# ============================================================
# MULTI-IMAGE ANNOTATION (ONE REQUEST FOR A BATCH OF IMAGES)
# - Uses your SAME throttle() and generate_with_retry()
# - Returns a dict: {image_path: xml_string}
# - Saves each XML to an output folder (optional)
# ============================================================

def _make_multi_system_prompt(image_paths):
    # Put per-image metadata into the instruction so the model can generate correct <size> and <filename>
    lines = [
        "You are a professional image annotator.",
        "Return Pascal VOC XML for EVERY image provided.",
        "IMPORTANT:",
        "- Output ONLY XML, no markdown, no explanations.",
        "- For multiple images: output as a sequence of XML blocks.",
        "- Put a delimiter line exactly as: <<<END_XML>>> after each XML block.",
        "- Each XML must have the correct <filename> and <size> (width/height) for that image.",
        "- Use bounding boxes in [xmin, ymin, xmax, ymax] relative to the ORIGINAL image size."
    ]

    lines.append("")
    lines.append("Image metadata (use EXACT filenames and sizes):")
    for p in image_paths:
        with Image.open(p) as img:
            w, h = img.size
        lines.append(f"- {os.path.basename(p)} : width={w}, height={h}")

    return "\n".join(lines)


def _split_xml_blocks(text):
    """
    Splits model output into XML blocks using the delimiter <<<END_XML>>>.
    Returns list[str] XML blocks (non-empty).
    """
    if not text:
        return []
    # Remove any accidental code fences
    t = text.strip()
    if t.startswith("```"):
        t = t.replace("```xml", "").replace("```", "").strip()

    blocks = [b.strip() for b in t.split("<<<END_XML>>>")]
    blocks = [b for b in blocks if b]  # drop empty
    return blocks


def generate_multi_annotation(image_paths, *, out_dir=None, prnt=True):
    """
    Sends ONE Gemini request for a batch of images.
    Returns: dict {image_path: xml_string}

    If out_dir is provided, writes one .xml per image into out_dir with same base name.
    """

    if not image_paths:
        raise ValueError("image_paths is empty.")

    # Build system instruction with per-image sizes
    system_prompt = _make_multi_system_prompt(image_paths)

    # Build contents: start with a user instruction, then images
    contents = [
        "Annotate ALL images. Return Pascal VOC XML for each image, separated by <<<END_XML>>>."
    ]

    for img_path in image_paths:
        with open(img_path, "rb") as f:
            image_bytes = f.read()
        contents.append(types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))

    def do_call():
        throttle()  # respects RPM for every attempt
        return client.models.generate_content(
            model=GEMINI_MODEL,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0
            ),
            contents=contents
        )

    response = generate_with_retry(do_call)

    if not response or not response.text:
        raise RuntimeError("Empty response from Gemini (multi-image).")

    xml_blocks = _split_xml_blocks(response.text)

    # Best-effort mapping: we assume model outputs XML blocks in the SAME order as image_paths
    if len(xml_blocks) != len(image_paths):
        # Don’t silently mismatch
        raise RuntimeError(
            f"Expected {len(image_paths)} XML blocks but got {len(xml_blocks)}. "
            f"Increase clarity of prompt or reduce batch size."
        )

    results = {}
    for img_path, xml in zip(image_paths, xml_blocks):
        results[img_path] = xml

    # Optional save
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        for img_path, xml in results.items():
            base = os.path.splitext(os.path.basename(img_path))[0]
            out_xml = os.path.join(out_dir, base + ".xml")
            with open(out_xml, "w", encoding="utf-8") as f:
                f.write(xml)
        if prnt:
            print(f"[OK] Saved {len(results)} XML files to: {out_dir}")

    return results


# ============================================================
# EXAMPLE USAGE
# ============================================================

if Multi_IMAGE and False:
    images_to_process = [
        r"path/to/apple_1.jpg",
        r"path/to/apple_2.jpg",
    ]

    # Option A: just get the XML strings
    results = generate_multi_annotation(images_to_process, out_dir=None, prnt=True)
    for k, v in results.items():
        print("\n---", os.path.basename(k), "---\n")
        print(v)

    # Option B: save to a folder
    # results = generate_multi_annotation(images_to_process, out_dir="xml_out", prnt=True)


# ### Build xml annotation files

# In[19]:


if Multi_IMAGE:
    # Configuration
    n_images = n_images_per_cluster  # Staying safe within TPM limits
    #folder_path = fruits_val
    extension = '.jpg'

    # 1. Group files into chunks
    file_list = [f for f in os.listdir(folder_path) if f.endswith(extension)]
    chunks = [file_list[i:i + n_images] for i in range(0, len(file_list), n_images)]



# In[20]:


import os

# Assumes you already have:
# - generate_multi_annotation(image_paths, out_dir=None, prnt=True)  (from your code above)
# - folder_path, extension, chunks
# - CHUNK_INDEX_CONTINUE, CHUNK_INDEX_END
# - Multi_IMAGE

if Multi_IMAGE:
    total_chunks = len(chunks)
    print(f"Total chunks: {total_chunks}")
    print(f"Processing chunk range: [{CHUNK_INDEX_CONTINUE}, {CHUNK_INDEX_END})")

    for chunk_index, chunk in enumerate(chunks):
        if chunk_index < CHUNK_INDEX_CONTINUE:
            continue
        if chunk_index >= CHUNK_INDEX_END:
            break

        # Build full paths for this chunk
        image_paths = [os.path.join(folder_path, fn) for fn in chunk]

        try:
            # One request for this batch. Saving in-place as .xml next to images.
            # We write ourselves so we can continue on partial failures.
            results = generate_multi_annotation(image_paths, out_dir=None, prnt=False)

            # Save each XML next to its image
            saved = 0
            for img_path, xml in results.items():
                out_xml_path = os.path.splitext(img_path)[0] + ".xml"
                with open(out_xml_path, "w", encoding="utf-8") as f:
                    f.write(xml)
                saved += 1

            print(f"[OK] Batch {chunk_index+1}/{total_chunks}: saved {saved}/{len(image_paths)} XML files")

        except Exception as e:
            # If the whole batch fails (e.g., block count mismatch), log and continue
            print(f"[ERROR] Batch {chunk_index+1}/{total_chunks} (chunk_index={chunk_index}) failed: {e}")
            continue


# In[21]:


print(f'Chunk {CHUNK_INDEX_CONTINUE} - {CHUNK_INDEX_END-1} Completed')


# In[ ]:





# In[ ]:





# # Plot

# In[22]:


import os
import math
import random
import xml.etree.ElementTree as ET
from typing import List, Optional, Tuple

from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def _parse_voc_xml(xml_path: str) -> List[Tuple[str, int, int, int, int]]:
    """
    Returns list of (label, xmin, ymin, xmax, ymax) from a Pascal VOC XML file.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    objs = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue

        def _get_int(tag: str) -> int:
            v = bnd.findtext(tag)
            if v is None:
                raise ValueError(f"Missing <{tag}> in {xml_path}")
            return int(float(v))  # handles "12.0" etc.

        xmin = _get_int("xmin")
        ymin = _get_int("ymin")
        xmax = _get_int("xmax")
        ymax = _get_int("ymax")

        objs.append((name, xmin, ymin, xmax, ymax))
    return objs


def plot_images_with_voc_annotations(
    folder_path: str,
    n_columns: int = 4,
    *,
    image_exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png"),
    max_images: Optional[int] = 16,
    shuffle: bool = True,
    seed: int = 0,
    show_labels: bool = True,
    linewidth: float = 2.0,
    font_size: int = 9,
    fig_scale: float = 4.0,
):
    """
    Plots images in `folder_path` with VOC bounding boxes and class labels.
    Expects XML next to each image with same base name (e.g., img_001.jpg -> img_001.xml).

    Parameters
    ----------
    folder_path : str
        Directory containing images + corresponding .xml files.
    n_columns : int
        Number of columns in the plot grid.
    max_images : int | None
        Max number of images to plot. None = plot all.
    shuffle : bool
        Shuffle file order before selecting max_images.
    fig_scale : float
        Controls figure size (bigger = larger tiles).
    """

    # Collect image files
    files = [
        f for f in os.listdir(folder_path)
        if os.path.splitext(f.lower())[1] in image_exts
    ]
    if not files:
        raise FileNotFoundError(f"No images found in: {folder_path}")

    # Optionally shuffle
    if shuffle:
        random.seed(seed)
        random.shuffle(files)

    # Limit
    if max_images is not None:
        files = files[:max_images]

    n_images = len(files)
    n_rows = math.ceil(n_images / n_columns)

    fig_w = n_columns * fig_scale
    fig_h = n_rows * fig_scale
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(fig_w, fig_h))
    if n_rows == 1 and n_columns == 1:
        axes = [[axes]]
    elif n_rows == 1:
        axes = [axes]
    elif n_columns == 1:
        axes = [[ax] for ax in axes]

    for idx in range(n_rows * n_columns):
        r = idx // n_columns
        c = idx % n_columns
        ax = axes[r][c]
        ax.axis("off")

        if idx >= n_images:
            continue

        img_name = files[idx]
        img_path = os.path.join(folder_path, img_name)
        xml_path = os.path.splitext(img_path)[0] + ".xml"

        # Load image
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)

        # Load annotations if present
        if os.path.exists(xml_path):
            try:
                objs = _parse_voc_xml(xml_path)
            except Exception as e:
                ax.set_title(f"{img_name}\n(XML parse error)", fontsize=font_size)
                continue

            for (label, xmin, ymin, xmax, ymax) in objs:
                w = max(0, xmax - xmin)
                h = max(0, ymax - ymin)

                rect = patches.Rectangle(
                    (xmin, ymin), w, h,
                    fill=False,
                    linewidth=linewidth
                )
                ax.add_patch(rect)

                if show_labels and label:
                    ax.text(
                        xmin,
                        max(0, ymin - 3),
                        label,
                        fontsize=font_size,
                        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1),
                        verticalalignment="bottom",
                    )

            ax.set_title(f"{img_name} ({len(objs)} objs)", fontsize=font_size)
        else:
            ax.set_title(f"{img_name} (no XML)", fontsize=font_size)

    plt.tight_layout()
    plt.show()


# Example:
# plot_images_with_voc_annotations(fruits_train, n_columns=5, max_images=25, shuffle=True, seed=42)


# In[24]:


plot_images_with_voc_annotations(fruits_train, n_columns=5, max_images=None, shuffle=True, seed=42)


# In[25]:


plot_images_with_voc_annotations(fruits_test, n_columns=5, max_images=None, shuffle=True, seed=42)


# In[26]:


plot_images_with_voc_annotations(fruits_val, n_columns=5, max_images=None, shuffle=True, seed=42)


# In[ ]:




