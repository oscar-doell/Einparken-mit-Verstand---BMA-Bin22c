from fastapi import FastAPI, File, UploadFile, Form
from transformers import AutoTokenizer, AutoModelForCausalLM
from PIL import Image
import torch, io

app = FastAPI()

MODEL = r"MODEL_NAME"
IMAGE_TOKEN_INDEX = -200

print("Loading FastVLM… may take ~30–60 seconds…")

tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    trust_remote_code=True,
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

print("MODEL READY ")


@app.post("/analyze")
async def analyze(prompt: str = Form(...), image: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await image.read())).convert("RGB")

    messages = [{"role": "user", "content": f"<image>\n{prompt}"}]
    rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    pre, post = rendered.split("<image>", 1)
    pre_ids = tokenizer(pre, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    post_ids = tokenizer(post, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)

    img_tok = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype).to(model.device)
    input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1)

    px = model.get_vision_tower().image_processor(images=img, return_tensors="pt")["pixel_values"]
    px = px.to(model.device, dtype=model.dtype)

    with torch.no_grad():
        out = model.generate(input_ids, images=px, max_new_tokens=160)

    return {"result": tokenizer.decode(out[0], skip_special_tokens=True)}