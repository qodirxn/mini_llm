##Albatta. Quyidagi kodni `mini_llm.py` nomi bilan saqlang. Bu **noldan o‘rgatiladigan kichik, belgilar asosidagi model** — tayyor katta model emas. M1 va 8 GB RAM uchun hajmi kichraytirilgan. Ochiq o‘zbekcha Vikipediya matnidan cheklangan miqdorda foydalanadi.



import torch
from datasets import load_dataset


# -------------------- Asosiy sozlamalar --------------------

DATASET_NAME = "wikimedia/wikipedia"
DATASET_CONFIG = "20231101.uz"

# Datasetdan olinadigan matn miqdorini cheklash:
# 8 GB RAM uchun juda katta korpus yuklamaslik kerak.
MAX_CHARS = 600_000

BLOCK_SIZE = 128
BATCH_SIZE = 16
MAX_STEPS = 10000
LEARNING_RATE = 3e-4

EMBEDDING_SIZE = 128
NUM_HEADS = 4
NUM_LAYERS = 4
DROPOUT = 0.1

CHECKPOINT_PATH = "uzbek_mini_llm.pt"


# Apple Silicon'da MPS, aks holda CPU ishlatiladi.
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Qurilma: {DEVICE}")


# -------------------- Datasetni yuklash --------------------

print("O‘zbekcha Wikipedia datasetidan matn olinmoqda...")

# streaming=True butun datasetni birdaniga RAM'ga yuklamaydi.
dataset = load_dataset(
    DATASET_NAME,
    DATASET_CONFIG,
    split="train",
    streaming=True,
)

text_parts = []
char_count = 0

for row in dataset:
    article = row.get("text", "").strip()
    if not article:
        continue

    # Limitdan oshirmaslik uchun maqolani kerakli joyidan kesamiz.
    remaining = MAX_CHARS - char_count
    article = article[:remaining]

    text_parts.append(article)
    char_count += len(article)

    if char_count >= MAX_CHARS:
        break

text = "\n".join(text_parts)

if len(text) <= BLOCK_SIZE + 1:
    raise RuntimeError(
        "Datasetdan o‘qitish uchun yetarli matn olinmadi. "
        "Dataset nomi va konfiguratsiyasini tekshiring."
    )

print(f"Olingan belgilar soni: {len(text):,}")


# -------------------- Belgilarni raqamga aylantirish --------------------

# Bu sodda model har bir belgini alohida token sifatida o‘rganadi.
vocabulary = sorted(set(text))
char_to_id = {char: index for index, char in enumerate(vocabulary)}
id_to_char = {index: char for char, index in char_to_id.items()}

encoded_text = torch.tensor(
    [char_to_id[char] for char in text],
    dtype=torch.long,
)

# Matnning bir qismini tekshiruv uchun ajratamiz.
split_index = int(len(encoded_text) * 0.9)
train_data = encoded_text[:split_index]
val_data = encoded_text[split_index:]

if len(train_data) <= BLOCK_SIZE or len(val_data) <= BLOCK_SIZE:
    raise RuntimeError("O‘qitish yoki tekshiruv matni juda kichik.")


def get_batch(source):
    """Tasodifiy matn bo‘laklaridan o‘qitish batch'ini tayyorlaydi."""
    starts = torch.randint(
        0,
        len(source) - BLOCK_SIZE - 1,
        (BATCH_SIZE,),
    )

    offsets = torch.arange(BLOCK_SIZE + 1)
    chunks = source[starts[:, None] + offsets[None, :]]

    # Kirish: keyingi belgigacha bo‘lgan qism.
    # Maqsad: har bir pozitsiyadagi keyingi belgi.
    inputs = chunks[:, :-1].to(DEVICE)
    targets = chunks[:, 1:].to(DEVICE)

    return inputs, targets


# -------------------- Mini transformer modeli --------------------

class MiniLLM(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding = torch.nn.Embedding(
            vocab_size,
            EMBEDDING_SIZE,
        )

        # Transformer belgilar tartibini bilishi uchun pozitsiya embedding'i.
        self.position_embedding = torch.nn.Embedding(
            BLOCK_SIZE,
            EMBEDDING_SIZE,
        )

        layer = torch.nn.TransformerEncoderLayer(
            d_model=EMBEDDING_SIZE,
            nhead=NUM_HEADS,
            dim_feedforward=4 * EMBEDDING_SIZE,
            dropout=DROPOUT,
            batch_first=True,
        )

        self.transformer = torch.nn.TransformerEncoder(
            layer,
            num_layers=NUM_LAYERS,
        )

        self.output_layer = torch.nn.Linear(
            EMBEDDING_SIZE,
            vocab_size,
        )

    def forward(self, token_ids):
        batch_size, sequence_length = token_ids.shape

        positions = torch.arange(
            sequence_length,
            device=token_ids.device,
        )

        x = self.token_embedding(token_ids)
        x = x + self.position_embedding(positions)

        # Yuqori uchburchak maska kelajak belgilarini ko‘rishni taqiqlaydi.
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=token_ids.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        x = self.transformer(x, mask=causal_mask)
        return self.output_layer(x)


model = MiniLLM(len(vocabulary)).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
loss_function = torch.nn.CrossEntropyLoss()

print(f"Lug‘atdagi belgilar: {len(vocabulary)}")
print(f"Model parametrlari: {sum(p.numel() for p in model.parameters()):,}")


# -------------------- O‘qitish --------------------

model.train()

for step in range(1, MAX_STEPS + 1):
    inputs, targets = get_batch(train_data)

    optimizer.zero_grad(set_to_none=True)

    logits = model(inputs)

    # Model chiqishini va to‘g‘ri javoblarni loss hisoblashga moslaymiz.
    loss = loss_function(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
    )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 100 == 0:
        print(f"Qadam {step}/{MAX_STEPS} — loss: {loss.item():.4f}")


# -------------------- Modelni saqlash --------------------

torch.save(
    {
        "model_state": model.state_dict(),
        "vocabulary": vocabulary,
    },
    CHECKPOINT_PATH,
)

print(f"Model saqlandi: {CHECKPOINT_PATH}")


# -------------------- Matn yaratish --------------------

@torch.no_grad()
def generate(prompt, new_chars=300, temperature=0.8):
    """Boshlang‘ich matndan keyin model yaratgan belgilarni qaytaradi."""
    model.eval()

    # Lug‘atda yo‘q belgi uchrasa, bo‘sh joy bilan almashtiramiz.
    space_id = char_to_id.get(" ", 0)
    prompt_ids = [char_to_id.get(char, space_id) for char in prompt]

    if not prompt_ids:
        prompt_ids = [space_id]

    context = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=DEVICE,
    )

    for _ in range(new_chars):
        # Model faqat oxirgi BLOCK_SIZE belgini ko‘radi.
        context_window = context[:, -BLOCK_SIZE:]
        logits = model(context_window)

        # Harorat natijaning tasodifiyligini boshqaradi.
        next_char_logits = logits[:, -1, :] / temperature
        probabilities = torch.softmax(next_char_logits, dim=-1)

        next_id = torch.multinomial(probabilities, num_samples=1)
        context = torch.cat((context, next_id), dim=1)

    return "".join(id_to_char[index] for index in context[0].tolist())


print("\n--- Namuna ---")
print(generate("O‘zbekiston ", new_chars=300))