const player = document.querySelector("#player");
const video = player.querySelector("video");
const clipTitle = document.querySelector("#clip-title");
const probe = document.querySelector("#probe");
const narrow = matchMedia("(max-width: 36rem)");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const previews = [...document.querySelectorAll(".task video")];
const toggle = document.querySelector("#motion-toggle");
let motionEnabled = !reducedMotion.matches;
const visible = new Set();
const film = document.querySelector("#film-player");
const chapters = [...document.querySelectorAll(".chapters button")];
const sectionLinks = [...document.querySelectorAll(".mast nav a")];
const jumpTargets = sectionLinks.map(link => document.querySelector(link.hash));

function syncChapters() {
  const t = film.currentTime;
  chapters.forEach((button, index) => {
    const start = Number(button.dataset.start);
    const end = Number(chapters[index + 1]?.dataset.start ?? (film.duration || 48));
    if (t >= start && t < end) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
    button.style.setProperty("--played", Math.max(0, Math.min(100, (t - start) / (end - start) * 100)) + "%");
  });
}
chapters.forEach(button => button.addEventListener("click", () => {
  film.currentTime = Number(button.dataset.start);
  film.play().catch(() => {});
  syncChapters();
}));
document.querySelector(".chapters").hidden = false;
film.addEventListener("timeupdate", syncChapters);
film.addEventListener("seeked", syncChapters);
syncChapters();
function syncNavigation() {
  let active = -1;
  jumpTargets.forEach((el, i) => {
    if (el.getBoundingClientRect().top < window.innerHeight * 0.39) active = i;
  });
  if (window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 4) active = sectionLinks.length - 1;
  sectionLinks.forEach((el,i) => {
    if (i === active) el.setAttribute("aria-current", "location");
    else el.removeAttribute("aria-current");
  });
}
window.addEventListener("scroll", syncNavigation, {passive: true});
syncNavigation();

function playMuted(media) {
  media.muted = true;
  media.play().catch(() => {}); // Browsers with restrictive settings keep the poster.
}

function setProbeSource() {
  const base = "assets/project/friction-probe" + (narrow.matches ? "-mobile" : "");
  probe.autoplay = false;
  probe.poster = base + ".webp";
  if (probe.getAttribute("src") !== base + ".mp4") probe.src = base + ".mp4";
}
setProbeSource();
narrow.addEventListener("change", setProbeSource);

const inView = new Set();
const requestedPause = new Set();
const programmatic = new Set();
function syncFeatures() {
  for (const media of [film, probe]) {
    const canPlay = inView.has(media) && !player.open && !document.hidden;
    if (!canPlay && !media.paused) {
      programmatic.add(media);
      media.pause();
    } else if (canPlay && media.paused && !requestedPause.has(media) && !reducedMotion.matches) {
      media.play().catch(() => {});
    }
  }
}
for (const media of [film, probe]) {
  media.autoplay = false;
  media.muted = true;
  if (reducedMotion.matches) media.pause();
  media.addEventListener("play", () => requestedPause.delete(media));
  media.addEventListener("pause", () => {
    if (!programmatic.delete(media) && !document.hidden && inView.has(media)) requestedPause.add(media);
  });
}
if ("IntersectionObserver" in window) {
  const features = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting) inView.add(entry.target);
      else inView.delete(entry.target);
    }
    syncFeatures();
  });
  features.observe(film);
  features.observe(probe);
} else {
  inView.add(film);
  inView.add(probe);
  syncFeatures();
}

function updatePreviews() {
  syncFeatures();
  for (const preview of previews) {
    if (motionEnabled && visible.has(preview) && !player.open && !document.hidden) playMuted(preview);
    else preview.pause();
  }
  toggle.textContent = motionEnabled ? "Pause previews" : "Play previews";
}

for (const preview of previews) preview.autoplay = false;
if ("IntersectionObserver" in window) {
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting) visible.add(entry.target);
      else visible.delete(entry.target);
    }
    updatePreviews();
  }, { threshold: 0.15 });
  for (const preview of previews) observer.observe(preview);
} else {
  for (const preview of previews) visible.add(preview);
}
toggle.hidden = false;
toggle.addEventListener("click", () => { motionEnabled = !motionEnabled; updatePreviews(); });
document.addEventListener("visibilitychange", updatePreviews);
reducedMotion.addEventListener("change", () => {
  motionEnabled = !reducedMotion.matches;
  if (reducedMotion.matches) {
    for (const media of [film, probe]) {
      if (!media.paused) { programmatic.add(media); media.pause(); }
    }
  }
  updatePreviews();
});
updatePreviews();

if (typeof player.showModal === "function") {
  for (const link of document.querySelectorAll(".video-link")) {
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      clipTitle.textContent = link.dataset.task;
      video.src = link.href;
      player.showModal();
      updatePreviews();
      video.play().catch(() => {}); // Native controls remain available if autoplay is blocked.
    });
  }
  player.addEventListener("close", () => {
    video.pause();
    video.removeAttribute("src");
    video.load();
    updatePreviews();
  });
  player.addEventListener("click", (event) => {
    if (event.target !== player) return;
    const box = player.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom) player.close();
  });
}

const copyButton = document.querySelector("#copy-citation");
if (navigator.clipboard?.writeText) {
  copyButton.hidden = false;
  copyButton.addEventListener("click", async () => {
    const status = document.querySelector("#copy-status");
    try {
      await navigator.clipboard.writeText(document.querySelector("#bibtex").textContent);
      copyButton.textContent = "Copied";
      status.textContent = "Citation copied to clipboard.";
      setTimeout(() => { copyButton.textContent = "Copy BibTeX"; }, 1800);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(document.querySelector("#bibtex"));
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = "Citation selected for manual copying.";
      copyButton.textContent = "Text selected";
    }
  });
}
