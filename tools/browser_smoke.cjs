"use strict";
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
(async()=>{
  const b=await chromium.launch({headless:true});
  try{
    const p=await b.newPage();
    const errors=[];p.on("pageerror",e=>errors.push(e.message));
    await p.goto("http://127.0.0.1:8080/");
    await p.waitForFunction(()=>document.getElementById("status").textContent.includes("registros"));
    assert.match(await p.locator("#status").innerText(),/11\.659|11,659|11659/);
    assert.match(await p.locator("#total").innerText(),/1\.920|1,920|1920/);
    await p.locator("#query").fill("agua");
    assert.match(await p.locator("#total").innerText(),/^30 /);
    await p.locator("#split").selectOption("test");
    assert.match(await p.locator("#total").innerText(),/^10 /);
    const ev=p.waitForEvent("download");
    await p.locator("#batch").click();const d=await ev;
    const fs=require("node:fs");const req=JSON.parse(fs.readFileSync(await d.path(),"utf8"));
    assert.equal(req.dataset,"lsa64");assert.equal(req.split,"test");assert.equal(req.ids.length,10);
    await p.locator("#query").fill("");
    await p.locator("#dataset").selectOption("lsat");
    await p.locator("#split").selectOption("train");
    assert.match(await p.locator("#total").innerText(),/6\.747|6,747|6747/);
    const pose=await p.locator("#rows a").first().getAttribute("href");
    assert.ok(pose.includes("/2d50746aac2d6640a5d955e26264424b93401a28/poses/"));
    await p.locator("#split").selectOption("all");
    assert.equal(await p.locator("#batch").isDisabled(),true);
    assert.deepEqual(errors,[]);
    console.log("Browser verified: catalog, search, split, request export, pinned URLs and no all-split export.");
  }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
