from transformers import ProcessorMixin


class CustomProcessor(ProcessorMixin):

    attributes = ["tokenizer"]

    def __init__(self, tokenizer, **kwargs):
        super().__init__(tokenizer=tokenizer, **kwargs)

    def __call__(self, text=None, add_special_tokens=True, **kwargs):
        if text is None:
            raise ValueError("Text must be provided")
        return self.tokenizer(text, add_special_tokens=add_special_tokens, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def encode(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)