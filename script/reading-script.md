# Voice recording script — Geoff

Oct 11, 2026 · @Geoff Dudgeon

Record about 25 minutes in 15 takes of 1–2.5 minutes: one reference clip (T00), 12 training takes (T01–T12) and 2 held-out takes (H1, H2). A fine-tune wants 15–30 minutes of clean speech; more than that helps less than consistency does.

None of this is the video's narration: the clone voices that. **If you run short of time, record in this order:** T00 and T01 first, then H1 and H2 (needed for scoring), then T04–T07, then the rest. T00 + T01–T03 (about 7 min) is enough to compare the zero-shot clones; the fine-tunes improve with every take after that.

## How to record

**Set up the iPhone once**

- Settings › Apps › Voice Memos › Audio Quality: **Lossless**.
- Turn on Do Not Disturb or Airplane Mode, so no buzz or ring lands in a take.
- Never use Voice Memos' **Enhance Recording** or any mic mode. I clean the audio here.

**The room and the phone**

- A small, soft room: a bedroom with a bed, curtains and a rug, or a closet of clothes. Not a kitchen or a bathroom.
- No music, TV, fan, dishwasher or open window.
- The phone stands still, on a stand or a stack of books, about 20 cm (a hand-span) from your mouth, bottom edge toward you, a little off to the side so P and B sounds don't pop.
- Same chair, same spot, same distance for every take.
- Water nearby. Sit up.

**How to read**

- Use your **video voice**: friendly, upbeat, explaining software to a colleague. Same energy in every take, a touch slower than conversation.
- Read naturally; don't perform each word. Pause briefly between sentences.
- A slip: stop, pause two seconds, and say the whole sentence again. I cut the slip. Redo the whole take only if it's full of them.

**Each take**

1. New memo. Stay **silent for 3 seconds** (that's my noise profile).
2. Say the take's number, e.g. "Take five", then read it.
3. Stay silent for 2 seconds, then stop.
4. Rename the memo to the number, e.g. `T05`.
5. Share › **Save to Files** › iCloud Drive › **duo-voice-takes** (the folder is already there).

That folder syncs to the Mac mini through your own iCloud; nothing goes to any other service. I check each take as it lands and tell you here in chat whether to redo it. Send T00 and T01 first so I can check the setup before you do the rest.

## T00 · Reference clip (about 20 s)

This is the clip zero-shot cloning copies, so read it in your best, most natural video voice. Read it three times in the one memo, with a 2-second pause between; I keep the best.

> Hi, I'm Geoff. I built Duo because I kept losing track of my Claude Code sessions. Every project had its own pile of terminals, folders and notes. So I put them all in one window, where I can see what's running, what's waiting on me, and pick up right where I left off.

## T01–T03 · General sentences

These cover every English sound. Read them as plain statements, in the same friendly voice, with a short pause after each.

**T01**

1. The birch canoe slid on the smooth planks.
2. Glue the sheet to the dark blue background.
3. It's easy to tell the depth of a well.
4. These days a chicken leg is a rare dish.
5. Rice is often served in round bowls.
6. The juice of lemons makes fine punch.
7. The box was thrown beside the parked truck.
8. Four hours of steady work faced us.
9. A large size in stockings is hard to sell.
10. The boy was there when the sun rose.
11. A rod is used to catch pink salmon.
12. The source of the huge river is the clear spring.
13. Kick the ball straight and follow through.
14. Help the woman get back to her feet.
15. A pot of tea helps to pass the evening.
16. Smoky fires lack flame and heat.
17. The soft cushion broke the man's fall.
18. The salt breeze came across from the sea.
19. The girl at the booth sold fifty bonds.
20. The small pup gnawed a hole in the sock.

**T02**

1. Thursday's weather should be cooler, with a chance of thunder near the shore.
2. She measured the azure fabric twice, then usually cut it once.
3. Joy enjoyed the choir's rehearsal of the oyster song.
4. The genie judged each wish with a raised eyebrow.
5. Whether or not the weather clears, we'll leave at eight.
6. A thoughtful youth bathed the three wet puppies.
7. Vivid violet vines covered the villa's wall.
8. Zoe's zany zebra zigzagged through the zoo.
9. The quick brown fox jumps over the lazy dog.
10. Pack my box with five dozen liquor jugs.
11. Should Sean choose cheese or shellfish for lunch?
12. Hugh's huge hound hid behind the hedge.
13. The yellow yacht yawed in the yearly regatta.
14. Ruth's truth was rarely ruthless.
15. Leisure and pleasure are measured in treasure.
16. Wendy wondered why the wind went west.
17. The garage door groaned, then jammed halfway.
18. Ask the clerk for six crisp sheets of paper.
19. An honest answer often earns an hour of thanks.
20. Unique ideas rarely arrive on schedule.

**T03**

Read this one as a short story, with natural rises and falls.

When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow. The rainbow is a division of white light into many beautiful colors. These take the shape of a long round arch, with its path high above, and its two ends apparently beyond the horizon. There is, according to legend, a boiling pot of gold at one end. People look, but no one ever finds it. When a man looks for something beyond his reach, his friends say he is looking for the pot of gold at the end of the rainbow.

Last spring, my neighbor decided to build a vegetable garden. She bought seeds, soil, and a shovel, and spent a whole Saturday digging. By June, the zucchini had taken over. By August, she was leaving bags of it on every porch on the street. Nobody complained. Well, almost nobody. The family at the end of the block asked, very politely, whether she might try growing tomatoes next year.

Is it raining? No, it's just the sprinklers. Are you sure? Pretty sure. Let's go anyway.

## T04–T07 · Narration

This is the voice the model learns most from. Read each line as if the video were playing: warm, upbeat, a little slower than talking, a small pause between lines.

**T04 · Getting started**

1. Duo works with the Claude Code you already have installed; there's nothing new to sign up for.
2. Pick a folder, and Duo turns it into a project, with a short note about what it's for.
3. Every conversation you've had with Claude in that folder shows up right away.
4. You can keep several sessions going at once, and switch between them with a click.
5. When you come back the next morning, everything is exactly where you left it.
6. The bar at the top tells you which project you're in, and what it's waiting on.
7. If you're not sure where something is, search for it, and Duo takes you straight there.
8. It's a small thing, but it saves me a lot of hunting around every day.

**T05 · Projects and files**

1. Every project in Duo is just a folder on your Mac.
2. Open one, and you'll see its files on the left, its sessions in the middle, and whatever you're reading on the right.
3. Duo keeps a short note for each project, called PROJECT dot M D, with its goal and its next step.
4. Drag a file from the tree into the chat, and Claude knows exactly which one you mean.
5. Markdown opens in a real editor, so you can fix a typo without leaving the conversation.
6. When Claude edits a document you have open, its changes are highlighted, right where you're looking.
7. HTML opens as a page, so a prototype looks the way it will in a browser.
8. PowerPoint decks and Word documents open in a tab too.
9. Everything stays as plain files, so the tools you already use keep working.

**T06 · Sessions and attention**

1. Each session remembers its project, its title, and what it was doing.
2. Start a new one with Command N, and it opens in the right folder, every time.
3. When a session needs you, it moves to the Needs you column, whatever project it's in.
4. A permission prompt, a question, or a finished task: you'll see it there first.
5. Click it, answer, and get back to what you were doing.
6. Sessions you're finished with can be archived, and brought back whenever you need them.
7. Duo even keeps sessions past Claude Code's thirty-day cleanup, so your history doesn't quietly disappear.
8. Search finds anything you've written or discussed, across every project, by meaning as well as by words.

**T07 · Wrapping up**

1. That's Duo: your projects, your sessions, and your files, together in one window.
2. It's free, it runs on your Mac, and it works with the Claude Code you already have.
3. Download it from GitHub, open it, and every session you've ever run is right there.
4. There's a lot more to explore, so give it a try, and let me know what you think.
5. Thanks for watching!

## T08–T09 · Product words

These teach the model how you say our words. Say each term the way you'd say it in the video; letters in caps are spelled out.

**T08**

1. Duo works with Claude Code, Anthropic's command-line tool.
2. The Claude Code CLI runs in a terminal; Duo gives it a home.
3. Write the PRD first, then ask Claude to turn it into a plan.
4. Remote Control lets you check on a session from your phone.
5. Duo two is the command-line tool that lets Claude drive Duo.
6. Run duo two status to see what Duo is showing.
7. Open the API spec, the README, and the CHANGELOG side by side.
8. Press Command K to search, and Command N for a new session.
9. The file is called prd dash vee two dot M D.
10. Sonnet, Opus, and Haiku are Claude models; pick one with slash model.
11. Type slash, then the skill's name, and press Return.
12. Duo shows Markdown, HTML, JSON, YAML, and plain text.
13. A pull request on GitHub, a ticket in Linear, a page in Notion.
14. The MCP server connects Claude to your tools.
15. Use Git to commit, branch, and merge; the main branch is the trunk.

**T09**

1. Duo is a native Mac app, built in Swift, and it runs on macOS.
2. It's open source, and the releases are on GitHub.
3. Each project has a PROJECT dot M D, and a CLAUDE dot M D for Claude's own notes.
4. The session's transcript is a JSONL file, one line per turn.
5. The left pane, the middle pane, and the right pane.
6. Terminal mode, chat mode, and the Needs you queue.
7. Archive Session, or Delete Session, from the right-click menu.
8. Claude ran three tool calls: Read, Edit, and Bash.
9. Paste a screenshot, and you'll see a preview before you send it.
10. The UI updates in real time, over a local socket.
11. Version zero point two point eight shipped on October eight.
12. It took twelve minutes, forty-five seconds, and about thirty thousand tokens.
13. Settings, Projects, Sessions, Documents, and Search.
14. Check the console, the logs, and the URL in the address bar.
15. Shelf-scan, checkout-redesign, refunds-api-spec, and onboarding-v3 are sample projects.

## T10–T12 · Conversational

Looser and more natural, as if you were showing a friend. Questions should sound like questions; lists should sound like lists.

**T10 · Showing a friend**

Okay, so here's the thing I wanted to show you. You know how I always have about fifteen terminal windows open? Yeah. That stopped working for me a while ago. So I built this. It's called Duo. Every project gets its own space, and every session I've ever run with Claude is in there. See this column on the right? Those are the ones waiting on me. This one's asking for permission to run the tests. This one has a question about the database. And this one's just done. I click it, I read what it did, and I move on. Honestly, it's the first time in months I haven't lost track of something.

**T11 · Questions, lists and reactions**

1. Have you tried it yet?
2. Wait, which folder did you open that in?
3. Do you want the terminal, or would you rather use chat?
4. Why does it keep asking for permission?
5. Really? That's it? That was easy.
6. Oh, nice. I didn't know it could do that.
7. Hmm. Let me think about that for a second.
8. You'll need three things: a Mac, Claude Code, and about two minutes.
9. First, open the project. Then, start a session. Finally, ask Claude for what you want.
10. It's not magic. It's just well organized.
11. Red, orange, yellow, green, blue, indigo, violet.
12. Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday.
13. One, two, three, four, five, six, seven, eight, nine, ten.
14. Eleven, twenty, thirty-three, a hundred, a thousand, a million.
15. It's ten fifteen in the morning on the twelfth of October.

**T12 · A short explanation**

A lot of people ask me why I didn't just use an editor with a terminal built in. The short answer is that Claude Code isn't a tool you open for five minutes. It's more like a colleague who works on several things at once. And when you work that way, the hard part isn't the typing. It's keeping track. Which session was fixing the login bug? Which one was writing the release notes? Did the one in the other project ever finish? Duo answers those questions at a glance. It doesn't replace Claude Code. It just gives it a place to live, and gives you a way to see everything it's doing.

## H1–H2 · Held out for scoring

The model never trains on these. Tomorrow each fine-tune reads the same lines, and I score it against your real recording. Same narration voice as T04–T07.

**H1 · A walkthrough**

1. Here's a project I've been working on for a few weeks.
2. On the left are its files, and the sessions I've run in it are in the middle.
3. This one finished overnight, so it's waiting for me to take a look.
4. I'll open its notes on the right and read what it changed.
5. Everything looks good, so I'll archive the session and move on to the next one.
6. If I need it again later, it's one click away in the archive.

**H2 · New narration**

1. Let's start a new session in the checkout-redesign project.
2. Claude reads the PRD, asks two quick questions, and gets to work.
3. While it runs, I can switch to another project without losing my place.
4. When it's done, the session lands in Needs you, with a short summary of what changed.
5. I open the edited file on the right, and every change is highlighted.
6. If something looks wrong, I just say so in the chat, and Claude fixes it.
7. That's the whole loop: ask, check, and keep going.
