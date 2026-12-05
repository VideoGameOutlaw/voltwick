import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "test",
  timeout: 60000,
  use: {
    baseURL: "http://127.0.0.1:8471",
    launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  },
  webServer: {
    command: "python3 -m http.server 8471 --bind 127.0.0.1 --directory dist",
    url: "http://127.0.0.1:8471/index.html",
    reuseExistingServer: false,
  },
});
