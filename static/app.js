const composer = document.querySelector("#composer");
const promptInput = document.querySelector("#prompt");
const sendButton = document.querySelector("#send-button");
const chooseFileButton = document.querySelector("#choose-file");
const fileInput = document.querySelector("#file-input");
const attachments = document.querySelector("#attachments");
const attachmentList = document.querySelector("#attachment-list");
const modelSelect = document.querySelector("#model-select");
const effortSelect = document.querySelector("#effort-select");
const agentCount = document.querySelector("#agent-count");
const emptyState = document.querySelector("#empty-state");
const response = document.querySelector("#response");
const responseLabel = document.querySelector("#response-label");
const responseContent = document.querySelector("#response-content");

const MODEL_CONFIG = {
  "gpt-6-astra": {
    label: "GPT-6 Astra",
    efforts: ["low", "medium", "high", "xhigh", "max"],
  },
  "gpt-6.1-sol": {
    label: "GPT-6.1 Sol",
    efforts: ["low", "medium", "high", "xhigh", "max"],
  },
  "gpt-6-luna": {
    label: "GPT-6 Luna",
    efforts: ["none", "low", "medium", "high", "xhigh", "max"],
  },
};

const EFFORT_LABELS = {
  none: "None",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "XHigh",
  max: "Max",
};

const DEFAULT_MODEL = "gpt-6.1-sol";
const DEFAULT_EFFORT = "medium";
const ACTIVE_JOB_KEY = "smac.activeJobId";
const PENDING_JOB_KEY = "smac.pendingJob";
const POLL_INTERVAL_MS = 3000;
const RETRY_INTERVAL_MS = 5000;
const POLL_REQUEST_TIMEOUT_MS = 20000;
const MAX_MISSING_POLLS = 40;
const MISSING_JOB_GRACE_MS = MAX_MISSING_POLLS * POLL_INTERVAL_MS;
const SUBMISSION_STATUS_PROBE_MS = 10000;
const TERMINAL_STATUSES = new Set(["completed", "failed", "cancelled"]);
const AMBIGUOUS_HTTP_STATUSES = new Set([408, 409, 425, 429]);

const selectedFiles = new Map();
let activeJobId = null;
let isSubmitting = false;
let pollTimer = null;
let pollController = null;
let pollGeneration = 0;
let missingPolls = 0;
let missingJobGraceUntil = 0;
let lastRenderedMessage = "";
let clearPromptWhenJobConfirmed = false;
let submittedPromptText = null;
let submissionWatchdog = null;

function initializeModelSelector() {
  for (const [value, config] of Object.entries(MODEL_CONFIG)) {
    modelSelect.add(new Option(config.label, value));
  }

  modelSelect.value = DEFAULT_MODEL;
  rebuildEffortSelector(DEFAULT_EFFORT);
}

function rebuildEffortSelector(preferredEffort = effortSelect.value) {
  const supportedEfforts = MODEL_CONFIG[modelSelect.value].efforts;
  const selectedEffort = supportedEfforts.includes(preferredEffort)
    ? preferredEffort
    : supportedEfforts.includes(DEFAULT_EFFORT)
      ? DEFAULT_EFFORT
      : supportedEfforts[0];

  effortSelect.replaceChildren();
  for (const effort of supportedEfforts) {
    effortSelect.add(new Option(EFFORT_LABELS[effort], effort));
  }
  effortSelect.value = selectedEffort;
}

function fileKey(file) {
  return `${file.name}:${file.size}:${file.lastModified}`;
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

function resizePrompt() {
  promptInput.style.height = "auto";
  promptInput.style.height = `${Math.min(promptInput.scrollHeight, 220)}px`;
}

function updateSubmitState() {
  sendButton.disabled =
    promptInput.value.trim().length === 0 || isSubmitting || Boolean(activeJobId);
}

function renderAttachments() {
  attachmentList.replaceChildren();

  for (const [key, file] of selectedFiles) {
    const item = document.createElement("div");
    item.className = "attachment";

    const name = document.createElement("span");
    name.className = "attachment-name";
    name.textContent = file.name;
    name.title = file.name;

    const size = document.createElement("span");
    size.className = "attachment-size";
    size.textContent = formatFileSize(file.size);

    const remove = document.createElement("button");
    remove.className = "remove-file";
    remove.type = "button";
    remove.setAttribute("aria-label", `Remove ${file.name}`);
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      selectedFiles.delete(key);
      renderAttachments();
    });

    item.append(name, size, remove);
    attachmentList.append(item);
  }

  attachments.hidden = selectedFiles.size === 0;
}

function addFiles(files) {
  for (const file of files) {
    const key = fileKey(file);
    if (!selectedFiles.has(key)) selectedFiles.set(key, file);
  }
  renderAttachments();
  fileInput.value = "";
}

function collectSubmissionData() {
  return {
    prompt: promptInput.value.trim(),
    files: [...selectedFiles.values()],
    model: modelSelect.value,
    effort: effortSelect.value,
    agent_count: Number(agentCount.value),
  };
}

function buildRunFormData(submission, jobId) {
  const formData = new FormData();
  formData.append("job_id", jobId);
  formData.append("prompt", submission.prompt);
  submission.files.forEach((file) => formData.append("files", file));
  formData.append("model", submission.model);
  formData.append("effort", submission.effort);
  formData.append("agent_count", String(submission.agent_count));
  return formData;
}

function generateJobId() {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = [...bytes].map((value) => value.toString(16).padStart(2, "0"));
  return `${hex.slice(0, 4).join("")}-${hex.slice(4, 6).join("")}-${hex.slice(6, 8).join("")}-${hex.slice(8, 10).join("")}-${hex.slice(10).join("")}`;
}

function loadActiveJobId() {
  try {
    return localStorage.getItem(ACTIVE_JOB_KEY);
  } catch {
    return null;
  }
}

function saveActiveJobId(jobId) {
  try {
    localStorage.setItem(ACTIVE_JOB_KEY, jobId);
  } catch {
    // Polling remains available for the lifetime of this page.
  }
}

function removeStoredJobId() {
  try {
    localStorage.removeItem(ACTIVE_JOB_KEY);
  } catch {
    // No persistent storage is available.
  }
}

function markPendingSubmission(jobId) {
  missingJobGraceUntil = Date.now() + MISSING_JOB_GRACE_MS;
  try {
    localStorage.setItem(
      PENDING_JOB_KEY,
      JSON.stringify({ jobId, expiresAt: missingJobGraceUntil }),
    );
  } catch {
    // Recovery still works while this page remains open.
  }
}

function restorePendingSubmission(jobId) {
  try {
    const pending = JSON.parse(localStorage.getItem(PENDING_JOB_KEY) || "null");
    if (
      pending?.jobId === jobId &&
      Number.isFinite(pending.expiresAt) &&
      pending.expiresAt > Date.now()
    ) {
      missingJobGraceUntil = pending.expiresAt;
      return;
    }
    localStorage.removeItem(PENDING_JOB_KEY);
  } catch {
    try {
      localStorage.removeItem(PENDING_JOB_KEY);
    } catch {
      // No persistent storage is available.
    }
  }
  missingJobGraceUntil = 0;
}

function clearPendingSubmission() {
  missingJobGraceUntil = 0;
  try {
    localStorage.removeItem(PENDING_JOB_KEY);
  } catch {
    // No persistent storage is available.
  }
}

function setActiveJob(jobId) {
  activeJobId = jobId;
  saveActiveJobId(jobId);
  updateSubmitState();
}

function clearActiveJob() {
  activeJobId = null;
  removeStoredJobId();
  pollGeneration += 1;
  if (pollTimer !== null) window.clearTimeout(pollTimer);
  if (pollController !== null) pollController.abort();
  pollTimer = null;
  pollController = null;
  missingPolls = 0;
  clearPromptWhenJobConfirmed = false;
  submittedPromptText = null;
  clearPendingSubmission();
  updateSubmitState();
}

function clearSubmittedPrompt() {
  if (submittedPromptText !== null && promptInput.value === submittedPromptText) {
    promptInput.value = "";
    resizePrompt();
  }
  submittedPromptText = null;
  clearPromptWhenJobConfirmed = false;
  updateSubmitState();
}

function showMessage(label, message) {
  const signature = `${label}\n${message}`;
  if (signature === lastRenderedMessage) return;
  lastRenderedMessage = signature;
  responseLabel.textContent = label;
  responseContent.textContent = message;
  emptyState.hidden = true;
  response.hidden = false;
}

function statusMessage(job) {
  const modelLabel = MODEL_CONFIG[job.model]?.label || job.model;
  const effortLabel = EFFORT_LABELS[job.effort] || job.effort;
  const settings = `Model: ${modelLabel}\nEffort: ${effortLabel}\nAgents: ${job.agent_count}\nAttachments: ${job.attachment_count}`;
  const states = {
    starting: "Preparing the agent session…",
    running: "The agents are working…",
    requires_action: job.error || "The session is waiting for an external action.",
    connection_error:
      job.error || "Unable to reach OpenAI. Reconnecting to the same job…",
  };
  return `${states[job.status] || "Checking job status…"}\n\n${settings}`;
}

function renderJob(job) {
  if (job.status === "completed") {
    showMessage("Result", job.result || "The job completed without a result.");
    return;
  }
  if (job.status === "failed") {
    showMessage("Status", job.error || "The agent session failed.");
    return;
  }
  if (job.status === "cancelled") {
    showMessage("Status", job.error || "The agent session was cancelled.");
    return;
  }
  showMessage("Status", statusMessage(job));
}

function schedulePoll(jobId, generation, delay = POLL_INTERVAL_MS) {
  if (jobId !== activeJobId || generation !== pollGeneration) return;
  pollTimer = window.setTimeout(() => pollJob(jobId, generation), delay);
}

async function readJson(responseValue) {
  try {
    return await responseValue.json();
  } catch {
    return {};
  }
}

async function pollJob(jobId, generation) {
  if (jobId !== activeJobId || generation !== pollGeneration) return;
  const controller = new AbortController();
  pollController = controller;
  const timeout = window.setTimeout(
    () => controller.abort(),
    POLL_REQUEST_TIMEOUT_MS,
  );
  try {
    const statusResponse = await fetch(`/jobs/${encodeURIComponent(jobId)}`, {
      headers: { Accept: "application/json" },
      cache: "no-store",
      signal: controller.signal,
    });
    const job = await readJson(statusResponse);
    if (jobId !== activeJobId || generation !== pollGeneration) return;

    if (statusResponse.status === 404) {
      missingPolls += 1;
      const missingJobGraceActive = Date.now() < missingJobGraceUntil;
      if (!missingJobGraceActive || missingPolls >= MAX_MISSING_POLLS) {
        clearPromptWhenJobConfirmed = false;
        clearActiveJob();
        showMessage("Status", "The saved local job could not be found.");
        return;
      }
      showMessage("Status", "Waiting for the local job record…");
      schedulePoll(jobId, generation);
      return;
    }
    if (!statusResponse.ok) {
      throw new Error(job.error || "Unable to retrieve job status.");
    }

    clearPendingSubmission();
    if (
      clearPromptWhenJobConfirmed &&
      !["starting", "failed", "cancelled"].includes(job.status)
    ) {
      clearSubmittedPrompt();
    }
    missingPolls = 0;
    renderJob(job);
    if (TERMINAL_STATUSES.has(job.status)) {
      clearActiveJob();
      return;
    }
    schedulePoll(jobId, generation);
  } catch {
    if (jobId !== activeJobId || generation !== pollGeneration) return;
    showMessage(
      "Status",
      navigator.onLine
        ? "Connection interrupted. Reconnecting to the same job…"
        : "You are offline. The remote job may still be running; reconnecting when possible…",
    );
    schedulePoll(jobId, generation, RETRY_INTERVAL_MS);
  } finally {
    window.clearTimeout(timeout);
    if (pollController === controller) pollController = null;
  }
}

function beginPolling(jobId, delay = 0) {
  if (pollTimer !== null) window.clearTimeout(pollTimer);
  if (pollController !== null) pollController.abort();
  pollController = null;
  pollGeneration += 1;
  missingPolls = 0;
  const generation = pollGeneration;
  if (delay === 0) {
    void pollJob(jobId, generation);
  } else {
    schedulePoll(jobId, generation, delay);
  }
}

async function submitRun(submission, promptText) {
  const proposedJobId = generateJobId();
  clearPromptWhenJobConfirmed = true;
  submittedPromptText = promptText;
  setActiveJob(proposedJobId);
  markPendingSubmission(proposedJobId);
  isSubmitting = true;
  updateSubmitState();
  showMessage("Status", "Creating a durable agent session…");
  submissionWatchdog = window.setTimeout(() => {
    if (isSubmitting && activeJobId === proposedJobId) {
      beginPolling(proposedJobId);
    }
  }, SUBMISSION_STATUS_PROBE_MS);

  try {
    const runResponse = await fetch("/run", {
      method: "POST",
      body: buildRunFormData(submission, proposedJobId),
      headers: { Accept: "application/json" },
    });
    const job = await readJson(runResponse);
    if (activeJobId !== proposedJobId) return;
    if (runResponse.ok || job.job_id) clearPendingSubmission();

    if (!runResponse.ok) {
      if (job.job_id && TERMINAL_STATUSES.has(job.status)) {
        clearPromptWhenJobConfirmed = false;
        setActiveJob(job.job_id);
        renderJob(job);
        clearActiveJob();
        return;
      }

      const responseIsAmbiguous =
        runResponse.status >= 500 ||
        AMBIGUOUS_HTTP_STATUSES.has(runResponse.status);
      if (job.recoverable !== false && (job.job_id || responseIsAmbiguous)) {
        const recoverableJobId = job.job_id || proposedJobId;
        setActiveJob(recoverableJobId);
        if (job.status === "connection_error") {
          clearSubmittedPrompt();
          renderJob(job);
        } else {
          showMessage(
            "Status",
            "The submission acknowledgement was interrupted. Recovering the same job without resubmitting it…",
          );
        }
        beginPolling(recoverableJobId);
        return;
      }
      clearPromptWhenJobConfirmed = false;
      clearActiveJob();
      showMessage("Status", job.error || "The job could not be started.");
      return;
    }

    const acceptedJobId = job.job_id || proposedJobId;
    setActiveJob(acceptedJobId);
    renderJob(job);
    if (TERMINAL_STATUSES.has(job.status)) {
      if (job.status === "completed") clearSubmittedPrompt();
      else clearPromptWhenJobConfirmed = false;
      clearActiveJob();
    } else {
      clearSubmittedPrompt();
      beginPolling(acceptedJobId);
    }
  } catch {
    if (activeJobId !== proposedJobId) return;
    showMessage(
      "Status",
      "The submission acknowledgement was interrupted. Recovering the same job without resubmitting it…",
    );
    beginPolling(proposedJobId, POLL_INTERVAL_MS);
  } finally {
    if (submissionWatchdog !== null) {
      window.clearTimeout(submissionWatchdog);
      submissionWatchdog = null;
    }
    isSubmitting = false;
    updateSubmitState();
  }
}

promptInput.addEventListener("input", () => {
  resizePrompt();
  updateSubmitState();
});

promptInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    composer.requestSubmit();
  }
});

chooseFileButton.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => addFiles(fileInput.files));
modelSelect.addEventListener("change", () => rebuildEffortSelector());

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  if (activeJobId || isSubmitting) return;
  const submission = collectSubmissionData();
  if (!submission.prompt) return;
  void submitRun(submission, promptInput.value);
});

window.addEventListener("offline", () => {
  if (activeJobId) {
    showMessage(
      "Status",
      "You are offline. The remote job may still be running; reconnecting when possible…",
    );
  }
});

window.addEventListener("online", () => {
  if (activeJobId) beginPolling(activeJobId);
});

initializeModelSelector();
resizePrompt();

const storedJobId = loadActiveJobId();
if (storedJobId) {
  restorePendingSubmission(storedJobId);
  setActiveJob(storedJobId);
  showMessage("Status", "Recovering the saved job…");
  beginPolling(storedJobId);
} else {
  clearPendingSubmission();
  updateSubmitState();
}
