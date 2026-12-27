'use strict';
/*
 * GitHub math for this wiki.
 *
 * The pages are written so that GitHub shows their formulas: a formula inside a
 * sentence stands between dollar signs AND backticks, a formula of its own stands
 * in a code block of the language "math". Obsidian shows the backticks of the first
 * form and the source text of the second. This plug-in corrects both on screen.
 *
 * It changes no file, reads nothing but the page on screen, and uses no network.
 */
const { Plugin, finishRenderMath, loadMathJax, renderMath } = require('obsidian');

module.exports = class GitHubMath extends Plugin {
  async onload() {
    await loadMathJax();

    this.registerMarkdownCodeBlockProcessor('math', (source, element) => {
      element.appendChild(renderMath(source.trim(), true));
      return finishRenderMath();
    });

    this.registerMarkdownPostProcessor((element) => {
      for (const span of element.querySelectorAll('.math-inline')) {
        const source = span.textContent;
        if (source.length > 2 && source.startsWith('`') && source.endsWith('`')) {
          span.textContent = source.slice(1, -1);
        }
      }
    }, -1000);
  }
};
