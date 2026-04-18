const model = window.DIGIT_MODEL;

const canvas = document.querySelector("#digit-canvas");
const context = canvas.getContext("2d", { willReadFrequently: true });
const predictButton = document.querySelector("#predict-button");
const clearButton = document.querySelector("#clear-button");
const prediction = document.querySelector("#prediction");
const confidence = document.querySelector("#confidence");
const accuracyScore = document.querySelector("#accuracy-score");
const modelSummary = document.querySelector("#model-summary");
const probabilityList = document.querySelector("#probability-list");

let drawing = false;
let hasInk = false;

function setupCanvas() {
  context.fillStyle = "#000000";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.lineWidth = 22;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.strokeStyle = "#ffffff";
}

function pointerPosition(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * canvas.width,
    y: ((event.clientY - rect.top) / rect.height) * canvas.height,
  };
}

function startDrawing(event) {
  drawing = true;
  hasInk = true;
  const position = pointerPosition(event);
  context.beginPath();
  context.moveTo(position.x, position.y);
}

function draw(event) {
  if (!drawing) {
    return;
  }

  const position = pointerPosition(event);
  context.lineTo(position.x, position.y);
  context.stroke();
}

function stopDrawing() {
  drawing = false;
}

function clearCanvas() {
  setupCanvas();
  hasInk = false;
  prediction.textContent = "-";
  confidence.textContent = "Draw a digit to begin.";
  renderProbabilities(new Array(10).fill(0));
}

function cropDigit(source) {
  const imageData = source.getImageData(0, 0, canvas.width, canvas.height);
  const pixels = imageData.data;
  let minX = canvas.width;
  let minY = canvas.height;
  let maxX = 0;
  let maxY = 0;

  for (let y = 0; y < canvas.height; y += 1) {
    for (let x = 0; x < canvas.width; x += 1) {
      const index = (y * canvas.width + x) * 4;
      if (pixels[index] > 12) {
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
      }
    }
  }

  if (minX > maxX || minY > maxY) {
    return null;
  }

  const cropWidth = maxX - minX + 1;
  const cropHeight = maxY - minY + 1;
  const side = Math.max(cropWidth, cropHeight);
  const paddedX = minX - (side - cropWidth) / 2;
  const paddedY = minY - (side - cropHeight) / 2;
  return { x: paddedX, y: paddedY, side };
}

function vectorFromCanvas() {
  const crop = cropDigit(context);
  if (!crop) {
    return new Array(784).fill(0);
  }

  const working = document.createElement("canvas");
  working.width = 28;
  working.height = 28;
  const workingContext = working.getContext("2d", { willReadFrequently: true });
  workingContext.fillStyle = "#000000";
  workingContext.fillRect(0, 0, 28, 28);

  const targetSize = 20;
  const offset = 4;
  workingContext.drawImage(
    canvas,
    crop.x,
    crop.y,
    crop.side,
    crop.side,
    offset,
    offset,
    targetSize,
    targetSize
  );

  const imageData = workingContext.getImageData(0, 0, 28, 28).data;
  const vector = [];
  for (let index = 0; index < imageData.length; index += 4) {
    vector.push(imageData[index] / 255);
  }
  return vector;
}

function softmax(scores) {
  const maxScore = Math.max(...scores);
  const exp = scores.map((score) => Math.exp(score - maxScore));
  const total = exp.reduce((sum, value) => sum + value, 0);
  return exp.map((value) => value / total);
}

function predict(vector) {
  const scores = model.weights.map((digitWeights, digit) => {
    let score = model.bias[digit];
    for (let index = 0; index < vector.length; index += 1) {
      score += vector[index] * digitWeights[index];
    }
    return score;
  });

  return softmax(scores);
}

function renderProbabilities(probabilities) {
  probabilityList.innerHTML = "";
  probabilities.forEach((probability, digit) => {
    const row = document.createElement("div");
    row.className = "prob-row";

    const label = document.createElement("strong");
    label.textContent = digit;

    const track = document.createElement("div");
    track.className = "bar-track";

    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${Math.round(probability * 100)}%`;

    const value = document.createElement("span");
    value.textContent = `${Math.round(probability * 100)}%`;

    track.append(fill);
    row.append(label, track, value);
    probabilityList.append(row);
  });
}

function runPrediction() {
  if (!hasInk) {
    confidence.textContent = "Draw one digit first.";
    return;
  }

  const probabilities = predict(vectorFromCanvas());
  const bestDigit = probabilities
    .map((probability, digit) => ({ probability, digit }))
    .sort((a, b) => b.probability - a.probability)[0];

  prediction.textContent = bestDigit.digit;
  confidence.textContent = `${Math.round(bestDigit.probability * 100)}% confidence`;
  renderProbabilities(probabilities);
}

canvas.addEventListener("pointerdown", (event) => {
  canvas.setPointerCapture(event.pointerId);
  startDrawing(event);
});
canvas.addEventListener("pointermove", draw);
canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);

predictButton.addEventListener("click", runPrediction);
clearButton.addEventListener("click", clearCanvas);

accuracyScore.textContent = `${Math.round(model.metrics.testAccuracy * 10000) / 100}%`;
modelSummary.textContent = `${model.training.trainRows.toLocaleString()} training images, ${model.training.testRows.toLocaleString()} test images, ${model.training.epochs} training epochs.`;
setupCanvas();
renderProbabilities(new Array(10).fill(0));
