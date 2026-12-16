
/* REELMIND FRONTEND - BACKEND INTEGRATION */
const API_BASE = "https://research-methodology-netflix.research-movie-recommender.workers.dev/";

/* STORAGE HELPERS */
function readData(key, fallback = []) {
  try {
    const value = localStorage.getItem(key);
    return value ? JSON.parse(value) : fallback;
  } catch {
    return fallback;
  }
}

function saveData(key, value) {
  localStorage.setItem(key, JSON.stringify(value));
}

function getGenres() {
  return readData("reelmindGenres", []);
}

function getSessionId() {
  return sessionStorage.getItem("reelmindSessionId");
}

function getCondition() {
  return sessionStorage.getItem("reelmindCondition");
}

function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, char => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;"
  })[char]);
}

async function apiRequest(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {})
    }
  });

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }

  return data;
}

/* LOGIN */
const loginForm = document.getElementById("loginForm");

if (loginForm) {
  loginForm.addEventListener("submit", async event => {
    event.preventDefault();

    const participantKey =
      document.getElementById("participantKey").value.trim();
    const error = document.getElementById("loginError");
    const button = loginForm.querySelector("button[type='submit']");

    error.hidden = true;

    if (participantKey.length < 8 || participantKey.length > 128) {
      error.textContent = "Participant code must contain 8–128 characters.";
      error.hidden = false;
      return;
    }

    button.disabled = true;
    button.textContent = "Connecting...";

    try {
      const data = await apiRequest("/api/session", {
        method: "POST",
        body: JSON.stringify({ participant_key: participantKey })
      });

      sessionStorage.setItem("reelmindParticipantKey", participantKey);
      sessionStorage.setItem("reelmindSessionId", data.session_id);
      sessionStorage.setItem("reelmindUserId", data.user_id);
      sessionStorage.setItem("reelmindCondition", data.condition);
      sessionStorage.setItem("reelmindLoggedIn", "true");

      window.location.replace("index.html");
    } catch (err) {
      error.textContent = err.message;
      error.hidden = false;
      button.disabled = false;
      button.textContent = "Continue →";
    }
  });
}

/* SIGN OUT */
document.getElementById("signOutButton")?.addEventListener("click", () => {
  sessionStorage.clear();
  window.location.replace("login.html");
});

/* GENRE SELECTION */
const genreButtons = document.querySelectorAll("[data-genre]");
const selectedCount = document.getElementById("selectedCount");
const startBtn = document.getElementById("startBtn");
const genreError = document.getElementById("genreError");

function updateGenreSelection() {
  const count = document.querySelectorAll(
    "[data-genre].selected"
  ).length;

  if (selectedCount) selectedCount.textContent = `${count} selected`;
  if (startBtn) {
    startBtn.disabled = count < 2;
    startBtn.style.opacity = count < 2 ? "0.55" : "1";
  }
  if (genreError && count >= 2) genreError.hidden = true;
}

if (genreButtons.length) {
  genreButtons.forEach(button => {
    if (getGenres().includes(button.dataset.genre)) {
      button.classList.add("selected");
    }

    button.addEventListener("click", () => {
      button.classList.toggle("selected");
      updateGenreSelection();
    });
  });

  updateGenreSelection();
}

if (startBtn) {
  startBtn.addEventListener("click", async () => {
    const chosenGenres = [
      ...document.querySelectorAll("[data-genre].selected")
    ].map(button => button.dataset.genre);

    if (chosenGenres.length < 2) {
      if (genreError) genreError.hidden = false;
      return;
    }

    const participantKey = sessionStorage.getItem("reelmindParticipantKey");
    const sessionId = getSessionId();
    const userId = sessionStorage.getItem("reelmindUserId");

    if (!participantKey || !sessionId || !userId) {
      alert("Participant session not found. Please log in again.");
      window.location.replace("login.html");
      return;
    }

    startBtn.disabled = true;
    startBtn.textContent = "Saving preferences...";

    try {
      await apiRequest("/api/preferences", {
        method: "POST",
        body: JSON.stringify({
          participant_key: participantKey,
          session_id: sessionId,
          user_id: userId,
          preferred_genres: chosenGenres
        })
      });

      saveData("reelmindGenres", chosenGenres);
      window.location.href = "home.html";
    } catch (err) {
      if (genreError) {
        genreError.textContent = `Unable to save preferences: ${err.message}`;
        genreError.hidden = false;
      }
      startBtn.disabled = false;
      startBtn.textContent = "Explore movies →";
    }
  });
}

/* HOME ELEMENTS */
const movieGrid = document.getElementById("movieGrid");
const heroMovie = document.getElementById("heroMovie");
const genreSummary = document.getElementById("genreSummary");

let recommendations = [];
let activeMovieId = null;
let recommendationLoading = false;

function getMovie(movieId) {
  return recommendations.find(
    movie => movie.movie_id === movieId
  );
}

/* CONDITION C: GENRE CORRECTION PANEL */
function renderCorrectionPanel() {
  if (!heroMovie || getCondition() !== "C") return;

  const genres = getGenres();
  const panel = document.createElement("section");

  panel.className = "correction-panel";
  panel.style.cssText =
    "padding:18px;margin:20px 0;border:1px solid #555;border-radius:12px;";

  panel.innerHTML = `
    <p class="eyebrow">CONDITION C · USER CONTESTABILITY</p>
    <h3>Want to change your preferences?</h3>
    <p class="muted small">
      Remove a genre if it no longer represents your interests.
      Your next recommendations will reflect this correction.
    </p>
    <div class="correction-genres">
      ${genres.map(genre => `
        <button type="button" class="btn btn-outline"
          data-remove-genre="${escapeHTML(genre)}">
          Remove ${escapeHTML(genre)}
        </button>
      `).join("")}
    </div>
    <p class="muted small" id="correctionStatus" aria-live="polite"></p>
  `;

  heroMovie.parentNode.insertBefore(panel, heroMovie);
}

async function removeGenre(genre, button) {
  const status = document.getElementById("correctionStatus");
  button.disabled = true;
  if (status) status.textContent = "Updating preferences...";

  try {
    await apiRequest("/api/correction", {
      method: "POST",
      body: JSON.stringify({
        session_id: getSessionId(),
        remove_genre: genre
      })
    });

    const updatedGenres = getGenres().filter(item => item !== genre);
    saveData("reelmindGenres", updatedGenres);

    if (status) status.textContent = `${genre} removed. Updating recommendations...`;

    await loadRecommendations();
  } catch (err) {
    if (status) status.textContent = `Correction failed: ${err.message}`;
    button.disabled = false;
  }
}

/* MOVIE CARDS */
function createMovieCard(movie) {
  const id = escapeHTML(movie.movie_id);
  const title = escapeHTML(movie.title);
  const genre = escapeHTML(movie.genre);
  const year = escapeHTML(movie.release_year);

  return `
    <article class="movie-card">
      <div class="movie-poster"
        style="display:flex;flex-direction:column;align-items:center;
        justify-content:center;gap:12px;text-align:center;
        background:${({
          Action: "linear-gradient(145deg,#8b2525,#17101c)",
          Comedy: "linear-gradient(145deg,#b77b27,#352044)",
          Drama: "linear-gradient(145deg,#31516e,#17101c)",
          Horror: "linear-gradient(145deg,#31513c,#090909)",
          Romance: "linear-gradient(145deg,#a64d70,#351b3e)",
          Thriller: "linear-gradient(145deg,#49366d,#101018)",
          Fantasy: "linear-gradient(145deg,#315d70,#25163f)",
          History: "linear-gradient(145deg,#80613c,#211b18)",
          "Science Fiction": "linear-gradient(145deg,#245b79,#17102c)",
          Animation: "linear-gradient(145deg,#397d8a,#39245f)"
        }[movie.genre] || "linear-gradient(145deg,#51436f,#101018)")};">
        <span style="font-size:42px;">${({
          Action:"⚔️", Comedy:"🎭", Drama:"🎬", Horror:"🌙",
          Romance:"❤️", Thriller:"🔍", Fantasy:"✨",
          History:"🏛️", "Science Fiction":"🚀", Animation:"🎨"
        }[movie.genre] || "🎥")}</span>
        <span class="eyebrow">${genre}</span>
        <span style="font-size:10px;letter-spacing:3px;opacity:.7;">REELMIND</span>
      </div>
      <div class="movie-info">
        <h3>${title}</h3>
        <p>${year} · ${genre}</p>
        ${getCondition() !== "A" ? `
          <button class="btn" type="button" data-why="${id}">
            Why this movie?
          </button>
        ` : ""}
        <div class="modal-actions">
          <button class="btn btn-primary" type="button" data-accept="${id}">
            Accept
          </button>
          <button class="btn btn-outline" type="button" data-feedback="${id}">
            Reject
          </button>
        </div>
      </div>
    </article>
  `;
}

/* RENDER HOME */
function renderHome() {
  if (!movieGrid) return;

  const genres = getGenres();
  const hiddenIds = readData("reelmindRejectedMovies", []);
  const movies = recommendations.filter(
    movie => !hiddenIds.includes(movie.movie_id)
  );

  if (genreSummary) {
    genreSummary.textContent = genres.length
      ? `Your genres: ${genres.join(" · ")}`
      : "Your current preferences are being used for recommendations.";
  }

  if (!movies.length) {
    movieGrid.innerHTML = `
      <div class="empty-state">
        <h3>No more recommendations</h3>
        <p>You have reviewed all currently available recommendations.</p>
        <button class="btn btn-primary" id="emptyEditGenres" type="button">
          Edit genres
        </button>
      </div>
    `;
    if (heroMovie) heroMovie.innerHTML = "";
    return;
  }

  const featured = movies[0];

  if (heroMovie) {
    heroMovie.style.backgroundImage =
      "linear-gradient(90deg,#090909 0%,#090909df 42%,#09090925 100%),linear-gradient(0deg,#090909 0%,transparent 75%)";

    heroMovie.innerHTML = `
      <div class="hero-content">
        <p class="eyebrow">YOUR TOP PICK</p>
        <h1>${escapeHTML(featured.title)}</h1>
        <div class="movie-meta">
          <span class="meta-pill">${escapeHTML(featured.release_year)}</span>
          <span class="meta-pill">${escapeHTML(featured.genre)}</span>
        </div>
        <div class="modal-actions">
          ${getCondition() !== "A" ? `
            <button class="btn btn-primary" type="button"
              data-why="${escapeHTML(featured.movie_id)}">
              Why this movie?
            </button>
          ` : ""}
          <button class="btn btn-primary" type="button"
            data-accept="${escapeHTML(featured.movie_id)}">Accept</button>
          <button class="btn btn-outline" type="button"
            data-feedback="${escapeHTML(featured.movie_id)}">Reject</button>
        </div>
      </div>
    `;
  }

  movieGrid.innerHTML = movies.slice(1).map(createMovieCard).join("");

  document.querySelector(".correction-panel")?.remove();
  renderCorrectionPanel();
}

/* LOAD REAL BACKEND RECOMMENDATIONS */
async function loadRecommendations() {
  if (!movieGrid || recommendationLoading) return;

  recommendationLoading = true;
  movieGrid.innerHTML = "<p class='muted'>Loading recommendations...</p>";

  try {
    const sessionId = getSessionId();

    if (!sessionId) {
      throw new Error("Participant session not found. Please log in again.");
    }

    const data = await apiRequest(
      `/api/recommendations?session_id=${encodeURIComponent(sessionId)}&top_k=10`
    );

    recommendations = data.recommendations || [];

    if (data.condition !== getCondition()) {
      sessionStorage.setItem("reelmindCondition", data.condition);
    }

    renderHome();
  } catch (err) {
    movieGrid.innerHTML = `
      <div class="empty-state">
        <h3>Unable to load recommendations</h3>
        <p>${escapeHTML(err.message)}</p>
        <button class="btn btn-primary" id="retryRecommendations" type="button">
          Try again
        </button>
      </div>
    `;
  } finally {
    recommendationLoading = false;
  }
}

/* EDIT GENRES */
function editGenres() {
  window.location.href = "index.html";
}

document.getElementById("editGenresButton")
  ?.addEventListener("click", editGenres);

document.getElementById("editGenresTextButton")
  ?.addEventListener("click", editGenres);

/* MODAL HELPERS */
function openModal(id) {
  const modal = document.getElementById(id);
  if (modal) {
    modal.hidden = false;
    document.body.style.overflow = "hidden";
  }
}

function closeModal(id) {
  const modal = document.getElementById(id);
  if (modal) modal.hidden = true;

  const anyOpen = [...document.querySelectorAll(".modal-backdrop")]
    .some(item => !item.hidden);

  if (!anyOpen) document.body.style.overflow = "";
}

function closeAllModals() {
  document.querySelectorAll(".modal-backdrop").forEach(modal => {
    modal.hidden = true;
  });
  document.body.style.overflow = "";
}

/* EXPLANATION */
function showWhy(movieId) {
  const movie = getMovie(movieId);
  if (!movie || getCondition() === "A") return;

  const whyContent = document.getElementById("whyContent");
  const explanation = movie.explanation ||
    "No explanation is available for this recommendation.";

  whyContent.innerHTML = `
    <p class="muted small">
      ${escapeHTML(movie.release_year)} · ${escapeHTML(movie.genre)}
    </p>
    <div class="explanation-text">
      <p>${escapeHTML(explanation)}</p>
    </div>
    <div class="modal-actions">
      <button class="btn btn-primary" type="button"
        data-close="whyModal">Got it</button>
      <button class="btn btn-outline" type="button"
        data-feedback="${escapeHTML(movie.movie_id)}">
        This doesn't look right
      </button>
    </div>
  `;

  openModal("whyModal");
}

/* FEEDBACK */
function showFeedback(movieId) {
  activeMovieId = movieId;

  const movie = getMovie(movieId);
  const title = document.getElementById("feedbackMovieTitle");
  const form = document.getElementById("feedbackForm");
  const error = document.getElementById("feedbackError");

  if (title && movie) title.textContent = movie.title;
  if (form) form.reset();
  if (error) error.hidden = true;

  closeModal("whyModal");
  openModal("feedbackModal");
}

const feedbackForm = document.getElementById("feedbackForm");

if (feedbackForm) {
  feedbackForm.addEventListener("submit", async event => {
    event.preventDefault();

    const selectedReason = feedbackForm.querySelector(
      'input[name="reason"]:checked'
    );
    const error = document.getElementById("feedbackError");

    if (!selectedReason) {
      error.hidden = false;
      return;
    }

    error.hidden = true;

    const submitButton = feedbackForm.querySelector(
      'button[type="submit"]'
    );
    submitButton.disabled = true;

    try {
      await apiRequest("/api/feedback", {
        method: "POST",
        body: JSON.stringify({
          session_id: getSessionId(),
          movie_id: activeMovieId,
          feedback: "reject"
        })
      });

      const rejected = readData("reelmindRejectedMovies", []);
      if (!rejected.includes(activeMovieId)) rejected.push(activeMovieId);
      saveData("reelmindRejectedMovies", rejected);

      const reasons = readData("reelmindFeedbackReasons", []);
      reasons.push({
        movieId: activeMovieId,
        reason: selectedReason.value,
        comment: document.getElementById("otherReason").value.trim(),
        date: new Date().toISOString()
      });
      saveData("reelmindFeedbackReasons", reasons);

      closeModal("feedbackModal");
      renderHome();
      openModal("thanksModal");
    } catch (err) {
      error.textContent = `Unable to send feedback: ${err.message}`;
      error.hidden = false;
    } finally {
      submitButton.disabled = false;
    }
  });
}

/* ACCEPT RECOMMENDATION */
async function acceptRecommendation(movieId, button) {
  button.disabled = true;

  try {
    await apiRequest("/api/feedback", {
      method: "POST",
      body: JSON.stringify({
        session_id: getSessionId(),
        movie_id: movieId,
        feedback: "accept"
      })
    });

    button.textContent = "Accepted ✓";
  } catch (err) {
    button.disabled = false;
    alert(`Unable to record acceptance: ${err.message}`);
  }
}

/* BUTTON HANDLERS */
document.addEventListener("click", event => {
  const whyButton = event.target.closest("[data-why]");
  if (whyButton) {
    showWhy(whyButton.dataset.why);
    return;
  }

  const feedbackButton = event.target.closest("[data-feedback]");
  if (feedbackButton) {
    showFeedback(feedbackButton.dataset.feedback);
    return;
  }

  const acceptButton = event.target.closest("[data-accept]");
  if (acceptButton) {
    acceptRecommendation(acceptButton.dataset.accept, acceptButton);
    return;
  }

  const removeButton = event.target.closest("[data-remove-genre]");
  if (removeButton) {
    removeGenre(removeButton.dataset.removeGenre, removeButton);
    return;
  }

  if (event.target.closest("#retryRecommendations")) {
    loadRecommendations();
    return;
  }

  const closeButton = event.target.closest("[data-close]");
  if (closeButton) {
    closeModal(closeButton.dataset.close);
    return;
  }

  if (event.target.id === "emptyEditGenres") {
    editGenres();
    return;
  }

  if (event.target.classList.contains("modal-backdrop")) {
    closeAllModals();
  }
});

/* EVALUATION QUESTIONNAIRE */
const evaluationForm = document.getElementById("evaluationForm");

if (evaluationForm) {
  evaluationForm.addEventListener("submit", event => {
    event.preventDefault();

    const answers = {};
    const error = document.getElementById("evaluationError");

    for (const question of ["q1", "q2", "q3", "q4"]) {
      const selected = evaluationForm.querySelector(
        `input[name="${question}"]:checked`
      );

      if (!selected) {
        error.hidden = false;
        return;
      }

      answers[question] = Number(selected.value);
    }

    error.hidden = true;

    const comment = document.getElementById(
      "evaluationComment"
    ).value.trim();

    const evaluations = readData("reelmindEvaluations", []);
    evaluations.push({
      answers,
      comment,
      date: new Date().toISOString()
    });

    saveData("reelmindEvaluations", evaluations);

    evaluationForm.hidden = true;
    document.getElementById("evaluationThanks").hidden = false;
  });
}

/* INITIALIZE HOME */
if (movieGrid) {
  loadRecommendations();
}
