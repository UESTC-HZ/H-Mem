const languageMenu = document.querySelector('.language-menu');
const languageToggle = languageMenu.querySelector('summary');
const languageLinks = languageMenu.querySelectorAll('a');
const languagePaths = Array.from(languageLinks, (link) => link.getAttribute('href'));

function updateLanguageLinks() {
  languageLinks.forEach((link, index) => {
    link.setAttribute('href', languagePaths[index] + location.hash);
  });
}

updateLanguageLinks();
window.addEventListener('hashchange', updateLanguageLinks);

document.addEventListener('click', (event) => {
  if (languageMenu.open && !languageMenu.contains(event.target)) {
    languageMenu.open = false;
  }
});

languageMenu.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && languageMenu.open) {
    languageMenu.open = false;
    languageToggle.focus();
  }
});

const copyButton = document.querySelector('#copy-citation');
const citation = document.querySelector('#citation-text');
const copyStatus = document.querySelector('#copy-status');
const bibtex = citation.textContent.trim();

if (location.protocol === 'file:') {
  const downloadLink = document.querySelector('#download-citation');
  downloadLink.href = URL.createObjectURL(new Blob([bibtex + '\n'], { type: 'application/x-bibtex' }));
}

copyButton.hidden = false;
copyButton.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(bibtex);
    copyStatus.textContent = copyButton.dataset.copied;
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(citation);
    selection.removeAllRanges();
    selection.addRange(range);
    copyStatus.textContent = copyButton.dataset.selected;
  }
});
