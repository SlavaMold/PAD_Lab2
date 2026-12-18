"""Optional actual browser check; uses installed Microsoft Edge in headless mode."""
import json
import secrets
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    root = Path(__file__).resolve().parents[1]
    errors = []
    checks = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1366, "height": 900})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto("http://127.0.0.1:8088", wait_until="networkidle")
        page.locator("#email").fill("browser-"+secrets.token_hex(6)+"@example.org")
        page.locator("#password").fill(secrets.token_urlsafe(18))
        page.locator("#name").fill("Проверка интерфейса")
        page.locator("#register").click()
        page.locator("#workspace").wait_for(state="visible")
        page.locator("#recipe-list article").first.wait_for()
        checks.append("registration_and_catalogue")
        page.locator("#recipe-list article").first.get_by_role("button", name="Открыть", exact=True).click()
        page.locator("#recipe-detail").wait_for(state="visible")
        assert len(page.locator("#recipe-detail").inner_text()) > 50
        checks.append("recipe_content")
        page.locator('[data-tab="collections"]').click()
        page.locator("#collection-name").fill("Проверочная подборка")
        page.locator("#collection-form button").click()
        page.get_by_role("heading", name="Проверочная подборка").wait_for()
        checks.append("private_collection")
        page.locator('[data-tab="recipes"]').click()
        replies = iter(["2026-12-10", "2"])
        page.on("dialog", lambda dialog: dialog.accept(next(replies)))
        page.locator("#recipe-list article").first.get_by_role("button", name="В меню", exact=True).click()
        page.locator('[data-tab="plans"]').click()
        page.locator("#save-plan").click()
        page.locator("#plan-list article").first.wait_for()
        checks.append("meal_plan_from_recipe")
        page.locator('[data-tab="shopping"]').click()
        for attempt in range(20):
            if page.locator("#shopping-list .check").count():
                break
            page.wait_for_timeout(500)
            page.locator("#refresh-shopping").click()
        assert page.locator("#shopping-list .check").count() > 0
        page.locator("#shopping-list input[type=checkbox]").first.check()
        page.wait_for_timeout(300)
        page.locator("#refresh-shopping").click()
        page.wait_for_timeout(300)
        assert page.locator("#shopping-list input[type=checkbox]").first.is_checked()
        checks.append("asynchronous_shopping_and_purchase")
        page.locator('[data-tab="assistant"]').click()
        page.wait_for_function("document.getElementById('model-status').textContent.length > 0")
        checks.append("assistant_status")
        output = root / "data/verification"
        output.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(output / "ui-desktop.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        page.screenshot(path=str(output / "ui-mobile.png"), full_page=True)
        page.reload(wait_until="networkidle")
        assert page.locator("#auth").is_visible()
        assert not page.evaluate("Boolean(localStorage.length || sessionStorage.length)")
        checks.append("reload_forgets_session")
        browser.close()
    if errors:
        raise AssertionError("Browser JavaScript errors: " + "; ".join(errors))
    report = {"kind": "real_edge_browser", "checks": checks, "errors": 0}
    (output / "browser.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Browser | checks: " + str(len(checks)) + " | errors: 0")


if __name__ == "__main__":
    main()
