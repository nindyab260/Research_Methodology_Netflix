
const MOVIES = [
  {
    id: 1,
    title: "The Proposal",
    year: 2009,
    rating: "PG-13",
    duration: "1h 48m",
    genres: ["Comedy", "Romance"],
    description: "A demanding editor makes an unexpected proposal to her assistant to avoid deportation.",
    poster: "https://image.tmdb.org/t/p/w500/6HzsTSf9YAl7zdd8RZs1z7H0pY.jpg",
    reasons: [
      ["Genre preference", 94],
      ["Story and themes", 86],
      ["Personal discovery", 72]
    ]
  },
  {
    id: 2,
    title: "To All the Boys I've Loved Before",
    year: 2018,
    rating: "TV-14",
    duration: "1h 39m",
    genres: ["Romance", "Comedy"],
    description: "A quiet teenager's secret love letters unexpectedly turn her life upside down.",
    poster: "https://image.tmdb.org/t/p/w500/hKHZhUbIyUAjcSrqJThFGYIR6kI.jpg",
    reasons: [
      ["Genre preference", 96],
      ["Story and themes", 88],
      ["Personal discovery", 79]
    ]
  },
  {
    id: 3,
    title: "Enola Holmes",
    year: 2020,
    rating: "PG-13",
    duration: "2h 3m",
    genres: ["Drama", "Action"],
    description: "A clever young detective sets out to find her missing mother and solve a mystery.",
    poster: "https://image.tmdb.org/t/p/w500/riYInlsq2kf1AWoGm80JQW5dLKp.jpg",
    reasons: [
      ["Genre preference", 83],
      ["Story and themes", 91],
      ["Personal discovery", 78]
    ]
  },
  {
    id: 4,
    title: "Red Notice",
    year: 2021,
    rating: "PG-13",
    duration: "1h 58m",
    genres: ["Action", "Comedy"],
    description: "An FBI profiler teams up with a famous art thief in an international pursuit.",
    poster: "https://image.tmdb.org/t/p/w500/lAXONuqg41NwUMuzMiFvicDET9Y.jpg",
    reasons: [
      ["Genre preference", 89],
      ["Story and themes", 81],
      ["Personal discovery", 75]
    ]
  },
  {
    id: 5,
    title: "The Adam Project",
    year: 2022,
    rating: "PG-13",
    duration: "1h 46m",
    genres: ["Sci-Fi", "Action", "Comedy"],
    description: "A time-traveling pilot teams up with his younger self to save the future.",
    poster: "https://image.tmdb.org/t/p/w500/wFjboE0aFZNbVOF05fzrka9Fqyx.jpg",
    reasons: [
      ["Genre preference", 91],
      ["Story and themes", 85],
      ["Personal discovery", 81]
    ]
  },
  {
    id: 6,
    title: "The Gray Man",
    year: 2022,
    rating: "PG-13",
    duration: "2h 2m",
    genres: ["Action", "Thriller"],
    description: "A covert CIA operative becomes the target of a relentless international pursuit.",
    poster: "https://image.tmdb.org/t/p/w500/8cXbitsS6dWQ5gfMTZdorpAAzEH.jpg",
    reasons: [
      ["Genre preference", 87],
      ["Story and themes", 85],
      ["Personal discovery", 74]
    ]
  },
  {
    id: 7,
    title: "Nimona",
    year: 2023,
    rating: "PG",
    duration: "1h 41m",
    genres: ["Animation", "Action", "Comedy"],
    description: "A knight accused of a crime teams up with a shape-shifting teenager.",
    poster: "https://image.tmdb.org/t/p/w500/2NQljeavtfl22207D1kxLpa4LS3.jpg",
    reasons: [
      ["Genre preference", 92],
      ["Story and themes", 91],
      ["Personal discovery", 85]
    ]
  },
  {
    id: 8,
    title: "Leo",
    year: 2023,
    rating: "PG",
    duration: "1h 42m",
    genres: ["Animation", "Comedy"],
    description: "A classroom pet decides to help students navigate their everyday problems.",
    poster: "https://image.tmdb.org/t/p/w500/pD6sL4vntUOXHmuvJPPZAgvyfd9.jpg",
    reasons: [
      ["Genre preference", 93],
      ["Story and themes", 82],
      ["Personal discovery", 77]
    ]
  }
];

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

function getFeedback() {
  return readData("reelmindCorrections", []);
}

/* LOGIN */
const loginForm = document.getElementById("loginForm");

if (loginForm) {
  loginForm.addEventListener("submit", function (event) {
    event.preventDefault();

    const email = document.getElementById("email").value.trim();
    const password = document.getElementById("password").value;
    const error = document.getElementById("loginError");

    if (!email || password.length < 4) {
      error.hidden = false;
      return;
    }

    error.hidden = true;

    sessionStorage.setItem("reelmindUser", email);
    sessionStorage.setItem("reelmindLoggedIn", "true");

    window.location.replace("index.html");
  });
}

/* SIGN OUT */
document.addEventListener("DOMContentLoaded", function () {
  const signOutButton = document.getElementById("signOutButton");

  if (signOutButton) {
    signOutButton.addEventListener("click", function () {
      sessionStorage.removeItem("reelmindLoggedIn");
      sessionStorage.removeItem("reelmindUser");

      window.location.replace("login.html");
    });
  }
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

  if (selectedCount) {
    selectedCount.textContent = `${count} selected`;
  }

  if (startBtn) {
    startBtn.disabled = count < 2;
    startBtn.style.opacity = count < 2 ? "0.55" : "1";
  }

  if (genreError && count >= 2) {
    genreError.hidden = true;
  }
}

if (genreButtons.length > 0) {
  const previousGenres = getGenres();

  genreButtons.forEach(function (button) {
    if (previousGenres.includes(button.dataset.genre)) {
      button.classList.add("selected");
    }

    button.addEventListener("click", function () {
      button.classList.toggle("selected");
      updateGenreSelection();
    });
  });

  updateGenreSelection();
}

if (startBtn) {
  startBtn.addEventListener("click", function () {
    const chosenGenres = [
      ...document.querySelectorAll("[data-genre].selected")
    ].map(button => button.dataset.genre);

    if (chosenGenres.length < 2) {
      genreError.hidden = false;
      return;
    }

    saveData("reelmindGenres", chosenGenres);
    window.location.href = "home.html";
  });
}

/* CALCULATE DEMO MATCH SCORE */
function calculateMatch(movie) {
  const genres = getGenres();

  if (genres.length === 0) return 60;

  const matchingGenres = movie.genres.filter(
    genre => genres.includes(genre)
  ).length;

  return Math.min(
    99,
    Math.max(
      45,
      Math.round(55 + (matchingGenres / genres.length) * 40)
    )
  );
}

/* FILTER MOVIES THAT RECEIVED FEEDBACK */
function getRecommendedMovies() {
  const hiddenIds = getFeedback().map(item => item.movieId);

  return MOVIES
    .filter(movie => !hiddenIds.includes(movie.id))
    .map(movie => ({
      ...movie,
      match: calculateMatch(movie)
    }))
    .sort((a, b) => b.match - a.match);
}

/* CREATE MOVIE CARD */
function createMovieCard(movie) {
  return `
    <article class="movie-card">
      <div class="movie-poster">
        <img
          src="${movie.poster}"
          alt="${movie.title} poster"
          loading="lazy"
          onerror="this.style.opacity='0.15'"
        >
        <span class="match-badge">${movie.match}% Match</span>
      </div>

      <div class="movie-info">
        <h3>${movie.title}</h3>
        <p>${movie.year} · ${movie.duration}</p>

        <div class="movie-tags">
          ${movie.genres.map(genre =>
            `<span class="movie-tag">${genre}</span>`
          ).join("")}
        </div>

        <button
          class="btn"
          type="button"
          data-why="${movie.id}"
        >
          Why this movie?
        </button>
      </div>
    </article>
  `;
}

/* RENDER HOME */
const movieGrid = document.getElementById("movieGrid");
const heroMovie = document.getElementById("heroMovie");
const genreSummary = document.getElementById("genreSummary");

function renderHome() {
  if (!movieGrid) return;

  const genres = getGenres();
  const movies = getRecommendedMovies();

  if (genreSummary) {
    genreSummary.textContent = genres.length
      ? `Your genres: ${genres.join(" · ")}`
      : "Choose your favorite genres to personalize your recommendations.";
  }

  if (movies.length === 0) {
    movieGrid.innerHTML = `
      <div class="empty-state">
        <h3>No more recommendations</h3>
        <p>Try changing your genres to explore more movies.</p>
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
    heroMovie.style.backgroundImage = `
      linear-gradient(90deg, #090909 0%, #090909df 42%, #09090925 100%),
      linear-gradient(0deg, #090909 0%, transparent 75%),
      url("${featured.poster}")
    `;

    heroMovie.innerHTML = `
      <div class="hero-content">
        <p class="eyebrow">YOUR TOP PICK</p>
        <h1>${featured.title}</h1>

        <div class="movie-meta">
          <span class="meta-pill">${featured.year}</span>
          <span class="meta-pill">${featured.rating}</span>
          <span class="meta-pill">${featured.duration}</span>
          <span class="meta-pill">${featured.match}% Match</span>
        </div>

        <p>${featured.description}</p>

        <div class="modal-actions">
          <button class="btn btn-primary" type="button"
            data-why="${featured.id}">
            Why this movie?
          </button>

          <button class="btn btn-outline" type="button"
            data-feedback="${featured.id}">
            This doesn't look right
          </button>
        </div>
      </div>
    `;
  }

  movieGrid.innerHTML = movies.slice(1).map(createMovieCard).join("");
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

  if (!anyOpen) {
    document.body.style.overflow = "";
  }
}

function closeAllModals() {
  document.querySelectorAll(".modal-backdrop").forEach(modal => {
    modal.hidden = true;
  });

  document.body.style.overflow = "";
}

/* WHY THIS MOVIE */
let activeMovieId = null;

function showWhy(movieId) {
  const movie = MOVIES.find(
    item => item.id === Number(movieId)
  );

  if (!movie) return;

  activeMovieId = movie.id;

  const match = calculateMatch(movie);
  const whyContent = document.getElementById("whyContent");

  whyContent.innerHTML = `
    <p class="muted small">
      ${movie.year} · ${movie.genres.join(" · ")}
    </p>

    <div class="match-score">
      <div class="match-score-number">${match}%</div>
      <div class="match-score-label">
        <strong>Match with your taste</strong>
        <p>Based on your selected genres</p>
      </div>
    </div>

    <p class="explanation-text">${movie.description}</p>

    <div class="explanation-bars">
      ${movie.reasons.map(([label, value]) => `
        <div class="explanation-item">
          <div class="explanation-item-header">
            <span>${label}</span>
            <span>${value}%</span>
          </div>

          <div class="progress-track">
            <div class="progress-fill" style="width:${value}%"></div>
          </div>
        </div>
      `).join("")}
    </div>

    <div class="modal-actions">
      <button class="btn btn-primary" type="button"
        data-close="whyModal">Got it</button>

      <button class="btn btn-outline" type="button"
        data-feedback="${movie.id}">
        This doesn't look right
      </button>
    </div>
  `;

  openModal("whyModal");
}

/* FEEDBACK FORM */
function showFeedback(movieId) {
  activeMovieId = Number(movieId);

  const movie = MOVIES.find(
    item => item.id === activeMovieId
  );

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
  feedbackForm.addEventListener("submit", function (event) {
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

    const comment = document.getElementById("otherReason").value.trim();
    const feedback = getFeedback();

    feedback.push({
      movieId: activeMovieId,
      reason: selectedReason.value,
      comment: comment,
      date: new Date().toISOString()
    });

    saveData("reelmindCorrections", feedback);

    closeModal("feedbackModal");
    renderHome();
    openModal("thanksModal");
  });
}

/* BUTTON EVENT HANDLERS */
document.addEventListener("click", function (event) {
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
  evaluationForm.addEventListener("submit", function (event) {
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
      answers: answers,
      comment: comment,
      date: new Date().toISOString()
    });

    saveData("reelmindEvaluations", evaluations);

    evaluationForm.hidden = true;
    document.getElementById("evaluationThanks").hidden = false;
  });
}

/* INITIALIZE HOME PAGE */
renderHome();
