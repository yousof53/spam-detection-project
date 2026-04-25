const messageInput = document.getElementById("messageInput");
const analyzeBtn = document.getElementById("analyzeBtn");
const clearBtn = document.getElementById("clearBtn");
const exampleSpamBtn = document.getElementById("exampleSpamBtn");
const exampleHamBtn = document.getElementById("exampleHamBtn");
const inlineNotice = document.getElementById("inlineNotice");

const resultCard = document.getElementById("resultCard");
const predictionBadge = document.getElementById("predictionBadge");
const predictionText = document.getElementById("predictionText");
const confidenceText = document.getElementById("confidenceText");
const confidenceValue = document.getElementById("confidenceValue");
const confidenceBar = document.getElementById("confidenceBar");
const explanationText = document.getElementById("explanationText");
const featureChips = document.getElementById("featureChips");
const lengthText = document.getElementById("lengthText");

const probabilityDonut = document.getElementById("probabilityDonut");
const donutValue = document.getElementById("donutValue");
const spamProbText = document.getElementById("spamProbText");
const hamProbText = document.getElementById("hamProbText");
const featureBars = document.getElementById("featureBars");

const EXAMPLES = {
    spam: "Congratulations! You have been selected for a free gift card. Click now to claim your reward.",
    ham: "Hi, are we still meeting in the library after class to review the project report?"
};

function setNotice(message, tone = "neutral") {
    inlineNotice.textContent = message;
    inlineNotice.dataset.tone = tone;
}

function setLoading(isLoading) {
    analyzeBtn.disabled = isLoading;
    analyzeBtn.textContent = isLoading ? "Analyzing..." : "Analyze Message";
}

function resetUI() {
    resultCard.classList.remove("spam", "ham");
    predictionBadge.className = "prediction-badge neutral";
    predictionBadge.textContent = "Waiting for analysis";
    predictionText.textContent = "No result yet";
    confidenceText.textContent = "0.00%";
    confidenceValue.textContent = "0.00%";
    confidenceBar.style.width = "0%";
    explanationText.textContent = "The explanation will appear here after the model evaluates the message.";
    featureChips.innerHTML = '<span class="empty-state">No features to display yet.</span>';
    lengthText.textContent = "0 characters";
    probabilityDonut.style.setProperty("--spam-angle", "180deg");
    donutValue.textContent = "50%";
    spamProbText.textContent = "50.00%";
    hamProbText.textContent = "50.00%";
    featureBars.innerHTML = '<div class="empty-state">Bars will appear after analysis.</div>';
}

function renderFeatureChips(features) {
    if (!features.length) {
        featureChips.innerHTML = '<span class="empty-state">No strong features were detected for this message.</span>';
        return;
    }

    featureChips.innerHTML = features
        .map((feature) => `<span class="feature-chip">${feature.term}</span>`)
        .join("");
}

function renderFeatureBars(features) {
    if (!features.length) {
        featureBars.innerHTML = '<div class="empty-state">No feature bars are available for this message.</div>';
        return;
    }

    featureBars.innerHTML = features
        .map((feature) => `
            <div class="feature-row">
                <div class="feature-row-top">
                    <span class="feature-row-label">${feature.term}</span>
                    <span class="feature-kind">${feature.kind} | ${feature.relative_pct}%</span>
                </div>
                <div class="feature-row-track">
                    <div class="feature-row-fill" style="width: ${feature.relative_pct}%;"></div>
                </div>
            </div>
        `)
        .join("");
}

function applyPredictionState(result) {
    const isSpam = result.label === "spam";
    const confidence = Number(result.confidence).toFixed(2);

    resultCard.classList.remove("spam", "ham");
    resultCard.classList.add(isSpam ? "spam" : "ham");

    predictionBadge.className = `prediction-badge ${isSpam ? "spam" : "ham"}`;
    predictionBadge.textContent = result.prediction;

    predictionText.textContent = result.prediction;
    confidenceText.textContent = `${confidence}%`;
    confidenceValue.textContent = `${confidence}%`;
    confidenceBar.style.width = `${confidence}%`;
    explanationText.textContent = result.explanation;
    lengthText.textContent = `${result.message_length} characters`;

    renderFeatureChips(result.top_features || []);
    renderFeatureBars(result.top_features || []);

    const spamProbability = Number(result.spam_probability).toFixed(2);
    const hamProbability = Number(result.ham_probability).toFixed(2);
    probabilityDonut.style.setProperty("--spam-angle", `${result.spam_probability * 3.6}deg`);
    donutValue.textContent = `${Math.round(result.spam_probability)}%`;
    spamProbText.textContent = `${spamProbability}%`;
    hamProbText.textContent = `${hamProbability}%`;
}

async function analyzeMessage() {
    const message = messageInput.value.trim();

    if (!message) {
        setNotice("Please enter a message before running the analysis.", "warning");
        messageInput.focus();
        return;
    }

    setLoading(true);
    setNotice("Running the TF-IDF + Naive Bayes pipeline on the message...", "neutral");

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ message })
        });

        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        applyPredictionState(data);
        setNotice("Analysis complete. Review the result cards and visualization below.", "success");
    } catch (error) {
        setNotice(error.message, "error");
    } finally {
        setLoading(false);
    }
}

analyzeBtn.addEventListener("click", analyzeMessage);

clearBtn.addEventListener("click", () => {
    messageInput.value = "";
    resetUI();
    setNotice("The form has been cleared. Enter another message to continue.", "neutral");
    messageInput.focus();
});

exampleSpamBtn.addEventListener("click", () => {
    messageInput.value = EXAMPLES.spam;
    setNotice("A spam-style demo message has been loaded.", "neutral");
});

exampleHamBtn.addEventListener("click", () => {
    messageInput.value = EXAMPLES.ham;
    setNotice("A normal demo message has been loaded.", "neutral");
});

messageInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        analyzeMessage();
    }
});

resetUI();
