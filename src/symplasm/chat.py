from symplasm.engine import LIMIT, Client
from symplasm.rpc import connect


def generate(
    client: Client, prompt: str, ports: tuple[int, int], max_tokens: int
) -> str:
    ids = client.encode(prompt)
    if max_tokens <= 0 or len(ids) + max_tokens > LIMIT:
        raise ValueError(
            f"Invalid generation budget: {len(ids)} + {max_tokens}, limit {LIMIT}"
        )
    output: list[int] = []
    position = 0
    with connect(*ports) as route:
        for _ in range(max_tokens):
            hidden = route.forward(position, client.embed(ids))["b"]
            position += len(ids)
            logits = client.project(hidden[-1])
            if not logits.isfinite().all():
                raise ValueError(f"Non-finite logits at {position}")
            token = int(logits.argmax())
            if token == client.tokenizer.eos_token_id:
                break
            output.append(token)
            ids = [token]
    return client.tokenizer.decode(output, skip_special_tokens=True)
