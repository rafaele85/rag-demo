const hf = await import("@huggingface/transformers");

const main = async () => {
  const extractor = await hf.pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");

  const response = await extractor(
    ["A robot may not injure a human being or, through inaction, allow a human being to come to harm."],
    { pooling: "none", normalize: true }
  );
  console.log(response.tolist()[0].length);
};

void main();
