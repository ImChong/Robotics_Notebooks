(function () {
  var themeKey = 'robotics-notebooks-theme';
  var savedTheme = null;
  try {
    savedTheme = localStorage.getItem(themeKey);
  } catch (_e) { /* storage disabled in private mode */ }
  var dark = savedTheme ? savedTheme === 'dark' : true;
  var theme = dark ? 'dark' : 'light';
  var root = document.documentElement;
  root.setAttribute('data-theme', theme);

  var themeMeta = document.querySelector('meta[name="theme-color"]');
  if (themeMeta) {
    themeMeta.setAttribute('content', dark ? '#0a0b0d' : '#f5f4f0');
  }
})();
