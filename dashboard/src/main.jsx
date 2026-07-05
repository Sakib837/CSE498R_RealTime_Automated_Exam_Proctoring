import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./theme.css";

const saved = localStorage.getItem("theme") || "dark";
document.documentElement.setAttribute("data-theme", saved);

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
