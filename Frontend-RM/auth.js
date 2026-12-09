
(function () {
  const currentPage = window.location.pathname
    .split("/")
    .pop()
    .toLowerCase();

  const isLoginPage =
    currentPage === "" || currentPage === "login.html";

  const isLoggedIn =
    sessionStorage.getItem("reelmindLoggedIn") === "true";

  // Jika belum login, arahkan ke halaman login.
  if (!isLoggedIn && !isLoginPage) {
    window.location.replace("login.html");
    return;
  }

  // Jika sudah login, jangan biarkan kembali ke halaman login.
  if (isLoggedIn && isLoginPage) {
    window.location.replace("index.html");
  }
})();
