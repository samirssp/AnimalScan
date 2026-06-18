const IMAGE_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const fileInput = document.querySelector("#pet-photo");
const fileName = document.querySelector(".file-name");
const form = document.querySelector("#upload");
const button = document.querySelector("#predict-button");
const statusNode = document.querySelector("#status");
const resultNode = document.querySelector("#result");
const speciesNode = document.querySelector("#result-species");
const breedNode = document.querySelector("#result-breed");
const confidenceNode = document.querySelector("#result-confidence");

let session;
let labels = [];

function setStatus(message) {
  statusNode.textContent = message;
}

function formatBreed(value) {
  return value.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function softmax(values) {
  const maxValue = Math.max(...values);
  const exps = values.map((value) => Math.exp(value - maxValue));
  const sum = exps.reduce((total, value) => total + value, 0);
  return exps.map((value) => value / sum);
}

function imageToTensor(image) {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(image, 0, 0, IMAGE_SIZE, IMAGE_SIZE);

  const pixels = context.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE).data;
  const tensor = new Float32Array(1 * 3 * IMAGE_SIZE * IMAGE_SIZE);
  const channelSize = IMAGE_SIZE * IMAGE_SIZE;

  for (let index = 0; index < channelSize; index += 1) {
    const pixelIndex = index * 4;
    tensor[index] = (pixels[pixelIndex] / 255 - MEAN[0]) / STD[0];
    tensor[channelSize + index] = (pixels[pixelIndex + 1] / 255 - MEAN[1]) / STD[1];
    tensor[channelSize * 2 + index] = (pixels[pixelIndex + 2] / 255 - MEAN[2]) / STD[2];
  }

  return new ort.Tensor("float32", tensor, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
}

function loadImage(file) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = URL.createObjectURL(file);
  });
}

async function init() {
  button.disabled = true;
  try {
    const [loadedLabels, loadedSession] = await Promise.all([
      fetch("./labels.json").then((response) => response.json()),
      ort.InferenceSession.create("./model.onnx"),
    ]);
    labels = loadedLabels;
    session = loadedSession;
    button.disabled = false;
    setStatus("Модель готова. Можно загружать фото.");
  } catch (error) {
    setStatus("Не удалось загрузить model.onnx. Сначала экспортируй модель для GitHub Pages.");
    console.error(error);
  }
}

fileInput.addEventListener("change", () => {
  fileName.textContent = fileInput.files?.[0]?.name || fileName.dataset.empty;
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files?.[0];
  if (!file || !session) {
    return;
  }

  button.disabled = true;
  setStatus("Распознаю фото...");
  resultNode.classList.add("hidden");

  try {
    const image = await loadImage(file);
    const input = imageToTensor(image);
    const feeds = { [session.inputNames[0]]: input };
    const output = await session.run(feeds);
    const logits = Array.from(output[session.outputNames[0]].data);
    const probabilities = softmax(logits);
    const bestIndex = probabilities.indexOf(Math.max(...probabilities));
    const label = labels[bestIndex];

    speciesNode.textContent = label.species === "cat" ? "Кошка" : "Собака";
    breedNode.textContent = formatBreed(label.breed);
    confidenceNode.textContent = `${(probabilities[bestIndex] * 100).toFixed(1)}%`;
    resultNode.classList.remove("hidden");
    setStatus("Готово.");
  } catch (error) {
    setStatus("Не получилось распознать это фото.");
    console.error(error);
  } finally {
    button.disabled = false;
  }
});

init();
