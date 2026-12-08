"""Starts the UI, drives it through the scenario and saves screenshots to results/screenshots/ (needs: pip install playwright && playwright install chromium)"""
import subprocess, sys, time
from playwright.sync_api import sync_playwright
srv = subprocess.Popen([sys.executable, "ui_server.py", "8766"], stdout=subprocess.DEVNULL); time.sleep(2)
try:
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 1000}); pg.goto("http://127.0.0.1:8766"); pg.wait_for_timeout(500)
        shot = lambda n: pg.screenshot(path=f"results/screenshots/{n}.png", full_page=True)
        shot("01_initial")
        pg.click("text=Run agent"); pg.wait_for_timeout(600); shot("02_first_decision")
        pg.click("text=Why RequiresICU"); pg.wait_for_timeout(600); shot("03_resolution_proof")
        pg.click("text=New critical patient P4"); pg.wait_for_timeout(600)
        pg.click("text=ICU1 goes down"); pg.wait_for_timeout(800); shot("04_replanning_after_events")
        pg.click("text=Reset"); pg.wait_for_timeout(400); pg.click("text=Run agent"); pg.wait_for_timeout(500)
        pg.click("text=P2 deteriorates"); pg.wait_for_timeout(800); shot("05_deterioration")
        b.close()
finally:
    srv.terminate()
print("screenshots saved in results/screenshots/")
