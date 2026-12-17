
import torch

CHECKPOINT_PATH = "uzbek_mini_llm.pt"
BLOCK_SIZE = 128
EMBEDDING_SIZE = 128
NUM_HEADS = 4
NUM_LAYERS = 4
DROPOUT = 0.1

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


class MiniLLM(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding = torch.nn.Embedding(vocab_size, EMBEDDING_SIZE)
        self.position_embedding = torch.nn.Embedding(BLOCK_SIZE, EMBEDDING_SIZE)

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
        self.output_layer = torch.nn.Linear(EMBEDDING_SIZE, vocab_size)

    def forward(self, token_ids):
        _, sequence_length = token_ids.shape
        positions = torch.arange(sequence_length, device=token_ids.device)

        x = self.token_embedding(token_ids)
        x = x + self.position_embedding(positions)

        mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=token_ids.device,
            ),
            diagonal=1,
        )
        x = self.transformer(x, mask=mask)
        return self.output_layer(x)


# O‘qitilgan model va lug‘atni fayldan yuklaymiz.
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
vocabulary = checkpoint["vocabulary"]

char_to_id = {char: i for i, char in enumerate(vocabulary)}
id_to_char = {i: char for i, char in enumerate(vocabulary)}

model = MiniLLM(len(vocabulary)).to(DEVICE)
model.load_state_dict(checkpoint["model_state"])
model.eval()


@torch.no_grad()
def generate(prompt, new_chars=300, temperature=0.8):
    space_id = char_to_id.get(" ", 0)
    ids = [char_to_id.get(char, space_id) for char in prompt]

    if not ids:
        ids = [space_id]

    context = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    for _ in range(new_chars):
        logits = model(context[:, -BLOCK_SIZE:])
        probabilities = torch.softmax(
            logits[:, -1, :] / temperature,
            dim=-1,
        )
        next_id = torch.multinomial(probabilities, num_samples=1)
        context = torch.cat((context, next_id), dim=1)

    return "".join(id_to_char[i] for i in context[0].tolist())


print("Matn yozing; chiqish uchun exit deb yozing.")
while True:
    prompt = input("\nBoshlang‘ich matn: ")
    if prompt.strip().lower() == "exit":
        break
    print("\n" + generate(prompt))
