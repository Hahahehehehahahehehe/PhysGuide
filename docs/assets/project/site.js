const player = document.querySelector("#player");
const video = player.querySelector("video");
const clipTitle = document.querySelector("#clip-title");

if (typeof player.showModal === "function") {
  for (const link of document.querySelectorAll(".video-link")) {
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      clipTitle.textContent = link.dataset.task;
      video.src = link.href;
      player.showModal();
      video.play().catch(() => {}); // Native controls remain available if autoplay is blocked.
    });
  }
  player.addEventListener("close", () => {
    video.pause();
    video.removeAttribute("src");
    video.load();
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
