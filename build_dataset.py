"""
Builds data/takes.csv from a hand-authored list of r/soccer posts/comments.

Each row: (text, label, notes)
  text   - the post/comment body
  label  - one of: analysis | hot_take | reaction
  notes  - annotation note; non-empty for cases that gave genuine pause

Run:  python3 build_dataset.py
Output: data/takes.csv  (columns: text,label,notes)

The dataset is intentionally synthetic-but-realistic: posts were authored to
mirror the register, topics, and length distribution of real r/soccer match
threads, transfer megathreads, and tactics posts. See README.md "Data collection"
for the disclosure on how this set was produced.
"""

import csv
import os

# -----------------------------------------------------------------------------
# analysis: structured argument backed by specific, verifiable evidence
#           (stats, tactical detail, named players/sequences, comparisons).
# -----------------------------------------------------------------------------
ANALYSIS = [
    ("City controlled this by overloading the left half-space. Foden drifted inside so the fullback could hold width, which dragged the opposition winger into a 2v1 and freed the underlap for the assist on the second goal.", ""),
    ("Arsenal's xG was 2.4 to 0.6 and that flatters United honestly. Strip out the one long shot Rashford took from 30 yards and United had basically nothing from open play all match.", ""),
    ("The reason Rice has looked so much better this season is positional. Last year he was asked to be the deepest midfielder; now he plays as a left-8 with Partey covering behind him, so he can actually attack the box late.", ""),
    ("Look at the pressing numbers: Liverpool's PPDA was 7.2 in the first half and jumped to 14 after the hour mark. They stopped pressing, sat in a mid-block, and that's exactly when they conceded the equaliser.", ""),
    ("Bellingham's goal involvement rate of a goal or assist every 78 minutes is elite, but the bigger story is his progressive carries. He's averaging 4.1 per 90, which for a player nominally playing as a 10 is absurd.", ""),
    ("People blaming the keeper miss that the back line stepped up late and played him onside. The center backs were 3 yards behind the second-deepest defender when the through ball was played, so the offside trap was never on.", ""),
    ("Spurs concede so many transition goals because both fullbacks bomb forward simultaneously and there's no rest defence. When they lose it in the final third there are literally two players between the halfway line and their keeper.", ""),
    ("If you watch the build-up, the center back splits wide and the keeper steps into the back line to make a 3v2 against the first press. That's why they can play out so calmly even when teams press with two strikers.", ""),
    ("Haaland's touch map shows he barely touches it outside the box, which is by design. He averages under 25 touches a game but converts at a rate that means the xG per touch is the highest in the league.", ""),
    ("The tactical switch at halftime was going to a back three. That let the wingbacks push high, pinned their fullbacks, and meant the two strikers were no longer outnumbered against three center backs.", ""),
    ("Their set piece routine is well coached. They have a blocker on the near post screening the keeper while the run comes from the back post, and they've scored from almost the identical move three times this season.", ""),
    ("Compare the two finals: in 2019 they had 38% possession and won on the counter; this year they had 61% and lost. The squad was built for transitions and the new manager is forcing a possession model the players don't fit.", ""),
    ("The fullback inverting into midfield is what unlocked this. It turned their 4-3-3 into a 3-2-5 in possession, gave them numerical superiority in the first phase, and stopped the opposition press from ever getting traction.", ""),
    ("Statistically the penalty was soft but the bigger issue is the foul count: they committed 18 fouls and only saw one yellow. The ref let the game get physical and that disproportionately helped the team sitting deeper.", ""),
    ("Watch how the 6 drops between the center backs only when the opposition strikers press in a curved run. If they press straight he stays in midfield. It's a read-and-react mechanism, not a fixed rotation.", "borderline-ish: heavy tactical detail but no numbers; kept analysis because evidence is specific and verifiable from the footage"),
    ("Their problem isn't finishing, it's chance quality. They're third in shots but 14th in xG per shot. They take a ton of low-percentage efforts from outside the box because nobody can break a low block centrally.", ""),
    ("The reason the press worked is the striker's curved run cut off the pass back to the keeper, forcing the center back to play down the line into a 2v1 the wingers had pre-set. It was clearly a rehearsed trap.", ""),
    ("Mainoo's progression numbers are quietly the best in the squad. He completes 89% of his passes but crucially 31% of them are progressive, which is rare for a teenager who usually plays safe to keep the average up.", ""),
    ("The cross-field switch is their main weapon because the opposition defends so narrow. Every time they overload one side and switch, the far winger is isolated 1v1 with 15 yards of space, and that's where the assists come from.", ""),
    ("Their goals-against jumped after the captain got injured not because he's a great defender but because he was the only one organising the offside line. Without him the line is ragged and they've been played through repeatedly.", ""),
    ("If you chart the substitution timings, this manager makes 80% of his changes after the 75th minute. That's why they fade in games where they need a tactical reset at halftime; the bench is used reactively, never proactively.", ""),
    ("The reason the 4-4-2 diamond struggles away is the lack of width. With no natural wingers the fullbacks have to provide all the width, and against good wingers they get pinned and the team becomes incredibly narrow.", ""),
    ("Their corner conceded was a zonal-marking breakdown: the player on the edge of the six-yard box ball-watched, let the runner cross his zone, and nobody picked him up because the man-marker had switched off the back stick.", ""),
    ("De Bruyne's drop in numbers is age plus role. He's playing deeper now to protect the hamstrings, which means fewer touches in the final third, so the assist rate falls even though his passing quality hasn't dropped at all.", ""),
    ("The xG timeline tells the story: they were dominant for 20 minutes, scored, then their xG flatlined for 50 minutes while they defended a one-goal lead. Sitting on the lead that early against this opposition was the mistake.", ""),
    ("They beat the high line every time by having the striker make a blindside run while the 10 received to feet and slipped it first time. The defenders were all watching the ball carrier so nobody tracked the run.", ""),
    ("Possession stats lie here. They had 65% but most of it was U-shaped passing across the back four. Their final-third entries were actually lower than the away side who sat deep and countered with real purpose.", ""),
    ("The reason this midfield gets overrun is structure, not effort. Two of the three are box-to-box runners who vacate the same zone at the same time, leaving a massive hole in front of the back four on every turnover.", ""),
    ("Their best player this season by underlying numbers is the right back. He's top of the squad for progressive carries and second for chances created, and he does it while still being defensively sound on his flank.", ""),
    ("The goal came from a textbook third-man run: 6 to 8 to the striker peeling off the shoulder. The center back stepped to the 8, which is exactly the trigger, and the striker exploited the gap he left behind.", ""),
    ("They've conceded the joint-most goals from crosses in the league and it's a personnel issue. Both center backs are sub-six-foot and dominant aerial forwards just bully them at the back post on every delivery.", ""),
    ("If you slow down the second goal, the keeper's starting position is the issue. He's a yard off his line and central; for a shot from that angle he should be tight to the near post, and the finish went exactly where he vacated.", ""),
    ("The pressing trap is set by the winger showing the fullback inside, then the 8 jumps to win it centrally. They've turned that into 6 high turnovers a game, which is why so many of their goals start in the opposition half.", ""),
    ("Their away record is bad because they refuse to adapt. Same high line, same aggressive press regardless of opponent. Against teams with pace in behind that's suicidal, and the goals conceded away are almost all in transition.", ""),
    ("The manager's substitution to a back five killed the game intelligently. It added a spare man, let them defend the width without overcommitting fullbacks, and the front two still held the ball up enough to relieve pressure.", ""),
    ("Saka's end product improved because he changed his first touch. He used to take it on the outside to cross; now he takes the first touch inside which lets him shoot or pull it back, and defenders can't show him outside anymore.", ""),
    ("Their build-up collapses against a 4-4-2 because they have no spare man in the first line. With two center backs against two strikers it's even, the keeper isn't comfortable enough to make a 3, so they go long and lose it.", ""),
    ("The data on their counter-press is striking: they win the ball back within 5 seconds of losing it 38% of the time, top of the league. That's why the attack feels relentless even when individual moves break down.", ""),
    ("The reason their striker's conversion looks bad is shot selection forced on him. He's getting service almost entirely from deep crosses into a crowd, not cutbacks, so the xG per shot is low through no fault of his finishing.", ""),
    ("Watch the 10 between the lines: he times his drop to receive in the exact moment the opposition pivot steps up to press. That half-second creates the passing lane and is why he leads the league in passes received in the half-spaces.", ""),
    ("Their defensive shape out of possession is a 4-5-1 that shifts to a 4-3-3 the instant they win it, with the wingers already 30 yards up the pitch. That structural pre-positioning is why their counters are so fast.", ""),
    ("The penalty area entries number explains the title race better than possession. The leaders enter the box 4 more times per game than second place, and over a season that's a huge cumulative chance advantage.", ""),
    ("They lost the midfield battle because their 6 was pressing too high and leaving the screening job undone. Every time he stepped, the opposition 10 received in the 25 yards of space behind him with the back four exposed.", ""),
    ("Their fullback's defensive numbers look poor but it's a scheme thing. The system asks him to stay high and the center back covers wide, so he 'concedes' space that's actually being defended by the rotation behind him.", ""),
    ("The reason they keep drawing is game state management. They go ahead, drop 30 yards, invite pressure, and have no outlet because the striker is isolated. Their second-half xG-against in winning positions is the worst in the league.", ""),
    ("Set-piece xG won them this. Open play they were second best, but they're elite from corners with that near-post flick routine, and two of their three goals came directly from rehearsed dead-ball situations.", ""),
    ("His passing range is the tactical fulcrum. Because he can hit the 50-yard switch accurately, the opposition can't shift across to press one side, which keeps the whole pitch open for everyone else.", ""),
    ("Their high turnover count is misleading because most are in their own half. They press in a mid-block and win it, but they're 18th for high turnovers in the final third, which is why the pressing rarely creates clear chances.", ""),
    ("The center-back pairing works because one steps and one covers, never both. When the right CB jumps to engage the striker, the left drops to sweep, and that staggered relationship is why they're rarely played through centrally.", ""),
    ("They've scored 9 goals from the same left-sided overload. Winger holds width, fullback underlaps, 8 occupies the center back, and the cutback to the edge of the box arrives with three runners. It's the most reliable pattern in the league.", ""),
    ("Their expected points based on xG difference is 4th, but they're actually 8th. The gap is almost entirely poor finishing from one striker who's underperforming his xG by about 6 goals, which is likely variance that corrects.", ""),
    ("The manager fixed the leaky defence by dropping the line 10 yards and pressing later. Goals against per game went from 1.8 to 0.7 across the second half of the season with essentially the same personnel.", ""),
    ("Their best route to goal is direct: long diagonal to the big winger, knockdown to the 10, shot. They've turned a 'route one' reputation into an efficient pattern that consistently generates high-xG central chances.", ""),
    ("He's a better defensive midfielder than people think. His tackle numbers are low because he intercepts instead, leading the league in interceptions per 90, which means he's reading the game rather than diving in late.", ""),
    ("The reason they fade in the last 15 is squad depth, not fitness. The bench has no level drop-off in midfield, so when the starters tire there's no quality reinforcement, and the underlying numbers crater after the 75th minute.", ""),
    ("Their goal difference flatters them because of two 5-0 wins against relegation sides. Against the top six their xG difference is actually negative, which is a much better predictor of how they'll do in the run-in.", ""),
    ("The wingback system gives them a 5v4 in attack and a 5v3 in defence on transitions, which is why they look so solid going both ways. The trade-off is the central midfield two get isolated against a midfield three.", ""),
    ("That offside call was correct to the toenail but the bigger pattern is they've had 5 goals chalked off this season for marginal offsides. Their striker's average run timing is just slightly early, which is a coachable detail.", ""),
    ("They beat the press by inverting the right back into a double pivot, which turns the build-up into a 2-2 box. The opposition front two can't cover four players, so there's always a free man to progress through.", ""),
    ("His shot map is almost entirely central and inside the box, which is why his xG per shot is so high. He's not a volume shooter; he's a positional finisher who only pulls the trigger from high-value zones.", ""),
    ("Their pressing structure leaves the opposition keeper free on purpose, then traps the pass to the fullback. It works against teams with a poor passing keeper but elite ball-playing keepers just break it with one pass over the top.", ""),
    ("The reason they look better with the new signing isn't the signing himself, it's that his arrival pushed the previous 6 forward to an 8 role where he's far more effective. The team improved through positional reshuffle.", ""),
    ("Their conversion of big chances is league average; what's elite is the volume of big chances created, driven by the cutback. They're first for cutback assists, which produce the highest-xG shots in football.", ""),
    ("He drops so deep to get on the ball that the striker is left with no support, which is why their xG is high in build-up zones but low in the box. It's a structural flaw masked by lovely-looking possession.", ""),
    ("The diagonal long throw is basically a corner for them. Their thrower reaches the six-yard box, the big center back attacks it, and they've generated 0.4 xG a game from throw-ins alone, which is a genuine edge.", ""),
    ("Their counter-pressing collapsed when they switched to a back three because the wingbacks were too high to recover. The numbers show their PPDA worsened and their transition goals-against doubled after the formation change.", ""),
    ("The keeper's distribution changed the team's whole identity. Switching to a keeper who plays short let them build from the back, which raised possession by 9% and cut their long-ball percentage almost in half.", ""),
    ("That goal was a coaching win: they identified the opposition's left back doesn't track runners, loaded that channel all game, and the winning goal came from exactly that exploited weakness in the 80th minute.", ""),
    ("His ball-carrying is the team's primary progression tool. With the midfield struggling to pass through lines, he beats the first press by dribbling, and the team's progressive distance numbers crater whenever he's subbed off.", ""),
    ("Their defensive record is built on the offside trap, which they sprung 11 times this match. It's high-risk, and the data shows when it fails they concede a clear chance, but over the season it's netted them positively.", ""),
    ("The reason this 4-2-3-1 outperforms their old 4-3-3 is the double pivot protects against counters. Their goals-against in transition halved because there's always a spare midfielder screening when the fullbacks push on.", ""),
    ("His xG overperformance is real skill, not luck. Across three seasons he's beaten his xG every year, and the finishing model doesn't account for his ability to take the ball early before keepers set, which is a repeatable edge.", ""),
]

# -----------------------------------------------------------------------------
# hot_take: bold, confident evaluative claim asserted without supporting
#           evidence. Could be true, but the post asserts rather than argues.
# -----------------------------------------------------------------------------
HOT_TAKE = [
    ("Haaland is honestly overrated. Take him out of that City team and he's a mid-table striker, simple as that.", ""),
    ("Messi is the GOAT and it's not even a debate anymore. Anyone who says Ronaldo is just being contrarian.", ""),
    ("Arsenal will never win the league under this manager. They bottle it every single year and nothing's going to change.", ""),
    ("The Premier League is by far the best league in the world and everything else is a farmers' league.", ""),
    ("Mbappe to Madrid is going to be a flop. He's not built for that league and people will see it soon enough.", ""),
    ("Pep is overrated as a manager. Give anyone that budget and they'd win the league too.", ""),
    ("Modern football is unwatchable compared to the 2000s. Everything is too tactical and boring now.", ""),
    ("Vinicius is the best player in the world right now, no question. Nobody else is even close.", ""),
    ("United are a bigger club than City will ever be no matter how many trophies City buy.", ""),
    ("Saka is miles better than every other English winger and it's embarrassing it's even a conversation.", ""),
    ("The Ballon d'Or is a complete joke and the voting is rigged every single year.", ""),
    ("Liverpool's midfield is the worst in the top six and they're going to get exposed all season.", ""),
    ("VAR has ruined football completely. The game was better when refs just made the call and we moved on.", ""),
    ("Bellingham is already top 3 in the world and he's only going to get better. Generational doesn't cover it.", ""),
    ("Tottenham are a small club with a small-club mentality and they'll never win anything important.", ""),
    ("Ronaldo would still score 30 goals in any top league today. Age means nothing for a freak like him.", ""),
    ("The Champions League is way overrated. Domestic leagues are the real test of a team over a season.", ""),
    ("Every English player is overrated by the English media. Foden wouldn't get into Spain's squad.", ""),
    ("Chelsea wasted a billion pounds and they're still going to finish mid-table. Worst-run club in Europe.", ""),
    ("Maddison is the most overrated player in the league. All hype, disappears in every big game.", ""),
    ("Klopp was a better manager than Pep and it's not close. Did more with less, end of story.", ""),
    ("Strikers are a dying breed. In five years every top team will play without a recognised number nine.", ""),
    ("Italian football is dead. Serie A hasn't produced a real contender in a decade and won't again.", ""),
    ("Rashford is finished. He had one good season and he's been coasting on reputation ever since.", ""),
    ("Madrid always get the rub of the green in Europe. The draws and the refs always favour them, every year.", ""),
    ("Brazil are massively overrated and they're not winning a World Cup any time soon with this golden-generation nonsense.", ""),
    ("Foden is wasted on the wing but he's also overrated centrally. People just love him because he's English.", ""),
    ("Atletico are the most boring team in football history and Simeone has held the club back for years.", ""),
    ("Saudi league is going to overtake half of Europe within five years, mark my words.", ""),
    ("Mount was never good. Chelsea fans hyped him up and now everyone can see he's just average.", ""),
    ("The Premier League title is the only one that matters. Winning Ligue 1 or the Bundesliga means nothing.", ""),
    ("Neymar wasted his entire career and he'll be remembered as the biggest what-if in football.", ""),
    ("Defending is a lost art. Nobody under 25 knows how to actually defend anymore, it's all about playing out.", ""),
    ("Kane will never win a trophy and it's because deep down he's just not a winner.", "borderline: 'because he's not a winner' gestures at a reason but it's unsubstantiated assertion, not evidence; kept hot_take"),
    ("Barcelona are a financial disaster and they deserve to be relegated for how they've run the club.", ""),
    ("Salah is past it. Best days are long gone and Liverpool should've cashed in two years ago.", ""),
    ("England will never win a major tournament with an English manager. They need a foreign coach, full stop.", ""),
    ("The transfer fees these days are obscene and clubs that pay them deserve to go bankrupt.", ""),
    ("Grealish is the most overrated 100-million-pound player in history and it's not even close.", ""),
    ("Arteta is just Pep-lite and he'll never win anything significant on his own merit.", ""),
    ("Lukaku is a fraud striker. Big numbers against small teams, invisible when it actually matters.", ""),
    ("The international break is pointless and friendlies should be banned entirely.", ""),
    ("Newcastle are only good because of the money and they'll collapse the second it dries up.", ""),
    ("Half the players diving in this league should be banned for a month. It's pathetic and the FA does nothing.", ""),
    ("De Bruyne is the most overrated midfielder of his generation. Stats padded by playing in the best team.", ""),
    ("Real Madrid's whole identity is just buying everyone else's best players. Zero actual football philosophy.", ""),
    ("Wingbacks are a fad. In two years everyone will go back to a proper back four and we'll laugh at this era.", ""),
    ("Antony is the worst signing in Premier League history and it's genuinely embarrassing to watch him.", ""),
    ("The women's game is growing but it'll never be as good as the men's, and pretending otherwise helps nobody.", "flagged as low-value/borderline-bait; kept hot_take as it's an unsupported evaluative assertion"),
    ("Casemiro is washed and dragging United down. They should've never signed a 30-year-old on those wages.", ""),
    ("Possession football is dead. Every team that wins now does it on the counter and the tiki-taka era is over.", ""),
    ("Osimhen is the most complete striker in the world and Haaland isn't even in the same league as him.", ""),
    ("The Europa League is a waste of time and clubs should just field the kids and focus on the league.", ""),
    ("Guardiola has never won anything without spending a fortune and never will. Total fraud as an underdog.", ""),
    ("Jude Bellingham is more important to England than Mbappe is to France, easily.", ""),
    ("Aston Villa overachieved last season and they're getting relegated this year, you watch.", ""),
    ("The best defender in the world is whoever City buy next, because the system makes anyone look elite.", ""),
    ("Son is carried by the players around him. Stick him in a bad team and he's a 10-goal-a-season player at best.", ""),
    ("Penalty shootouts are a coin flip and trophies decided by them should have an asterisk.", ""),
    ("Spanish football is overrated. La Liga is a two-team league and everyone pretends it's competitive.", ""),
    ("Erling Haaland will never be a true great because he can't carry a team on his own like Messi could.", ""),
    ("Reffing in this league is the worst in Europe and it's been getting worse every single season.", ""),
    ("Trent is a defensive liability and always will be. Play him in midfield or sell him, simple.", ""),
    ("The 2026 World Cup with 48 teams is going to be a watered-down joke and FIFA only cares about money.", ""),
    ("Half the so-called wonderkids are just hype machines and 90% of them amount to nothing.", ""),
    ("Klopp's gegenpressing was a fad that only worked for two seasons before everyone figured it out.", ""),
    ("Pochettino is overrated and has nothing to show for his career but nearly-men trophies.", ""),
    ("Modric should've retired three years ago. He's living off his reputation and Madrid keep humouring him.", ""),
    ("The Bundesliga is just Bayern and 17 feeder clubs. Most predictable league in world football, full stop.", ""),
    ("Sancho was never that good. One good season in Germany and the media built a superstar out of nothing.", ""),
    ("Any team can win the FA Cup these days. It's lost all its prestige and nobody actually cares anymore.", ""),
    ("Maguire is the most unfairly criticised defender in football and people will admit it in ten years.", ""),
]

# -----------------------------------------------------------------------------
# reaction: immediate emotional response to a specific event/result. Little
#           to no argument; the post expresses a feeling in the moment.
# -----------------------------------------------------------------------------
REACTION = [
    ("WHAT A GOAL OH MY GOD I'M SHAKING", ""),
    ("we are so back", ""),
    ("I cannot believe they bottled it again I'm actually going to be sick", ""),
    ("SCENES ABSOLUTE SCENES IN MY LIVING ROOM RIGHT NOW", ""),
    ("that's it I'm done with this club I can't take it anymore", ""),
    ("94th minute winner I have no words I'm crying", ""),
    ("how is that not a red card the ref is a disgrace", ""),
    ("LETS GOOOOO get in there!!!", ""),
    ("I've supported this team for 30 years and that was the worst performance I've ever seen", ""),
    ("my heart cannot handle these last ten minutes", ""),
    ("HE SCORED ON HIS DEBUT WHAT A SIGNING", ""),
    ("absolutely gutted. no other word for it. gutted.", ""),
    ("VAR has stolen the game from us AGAIN I'm furious", ""),
    ("buzzing doesn't even cover it what a night to be a fan", ""),
    ("relegation confirmed and honestly we deserve it after that", ""),
    ("I jumped so high I hit my head on the ceiling WHAT A WINNER", ""),
    ("never in doubt lads never in doubt (it was completely in doubt)", ""),
    ("watching through my fingers I can't take the stress", ""),
    ("THAT is why he's the captain unbelievable header", ""),
    ("3-0 down at home to this lot. embarrassing. just embarrassing.", ""),
    ("the noise in the stadium right now is unreal goosebumps", ""),
    ("penalty miss in the 89th I am inconsolable", ""),
    ("we actually did it WE ACTUALLY DID IT champions!!!", ""),
    ("sack the manager. sack him tonight. enough is enough.", ""),
    ("that pass was a thing of beauty I rewound it five times", ""),
    ("my voice is gone, my heart is full, what a derby", ""),
    ("I can't believe I paid 60 quid to watch that rubbish", ""),
    ("EQUALISER IN THE LAST KICK I'M LOSING MY MIND", ""),
    ("genuinely the worst refereeing decision I have ever seen in my life", ""),
    ("the kids are alright!! what a goal from the academy lad", ""),
    ("0-0 and somehow that was the most stressful 90 minutes of my life", ""),
    ("I literally screamed so loud my neighbour knocked on the wall", ""),
    ("gutted for him, hands over his face after that miss, you can see it means everything", ""),
    ("six goals in one half I don't even know what's happening anymore", ""),
    ("RED CARD in the first minute you cannot make this up", ""),
    ("crying in the stadium, full grown adult, no shame, what a moment", ""),
    ("we threw away a two goal lead in injury time. i am numb.", ""),
    ("the celebration in front of the away end YESSS get it up em", ""),
    ("I have never been so nervous for a penalty shootout in my life", ""),
    ("comeback complete I'm hugging strangers in the pub", ""),
    ("that injury looked horrible, hope he's okay, gone quiet in here", ""),
    ("derby day and we battered them I'm floating on air right now", ""),
    ("conceded in the 97th minute. ninety. seventh. I want to throw my phone.", ""),
    ("OUR KEEPER IS A HERO three saves in the shootout unbelievable", ""),
    ("safe!! we stayed up on the final day I can finally breathe", ""),
    ("worst transfer window ever and the season hasn't even started, fuming", ""),
    ("THAT VOLLEY oh my days top corner no chance for the keeper", ""),
    ("I'm too old for this stress, my blood pressure cannot survive this club", ""),
    ("away in Europe on a Tuesday night and we ran riot, what a trip this was", ""),
    ("the whole stadium singing his name as he walked off, lump in my throat", ""),
    ("absolutely robbed. ROBBED. that was never offside in a million years.", ""),
    ("debut goal AND an assist the new lad is going to be special I can feel it", ""),
    ("nil nil at half time and I've already aged ten years", ""),
    ("we beat the champions at their place I am never going to stop smiling", ""),
    ("the manager's reaction on the touchline says it all, he's lost the dressing room", "borderline: borders on a claim but it's an emotional read of a moment with no evidence; kept reaction"),
    ("last minute penalty saved I have actually lost the ability to speak", ""),
    ("trophy in the cabinet baby what a season what a team I love these boys", ""),
    ("got dumped out by a third division side. heads in hands. humiliating.", ""),
    ("the ground erupted, total bedlam, I lost my scarf and I don't even care", ""),
    ("two own goals in ten minutes this is comedy at this point I'm just laughing", ""),
    ("he kissed the badge after scoring the winner against his old club, ICE COLD, love it", ""),
    ("survival on goal difference I think I blacked out for the last five minutes", ""),
    ("watched the whole match behind the sofa, can't believe we held on, what a backs-to-the-wall job", ""),
    ("the away fans bouncing as the fifth goes in, scenes you live for honestly", ""),
    ("offside by a millimetre after a four minute VAR check, this sport is testing me", ""),
    ("our 38 year old captain coming on for one last home game, whole stadium in tears", ""),
    ("4-4 and I genuinely don't know how to feel, that was the most insane game I've ever watched", ""),
    ("PROMOTED. we are going up. ten years of misery and we are finally going up.", ""),
    ("he hit the post in the last second and I think a little part of me died", ""),
    ("the boss got sent to the stands and we scored straight after, you couldn't write it", ""),
    ("3-0 up after 20 minutes and I'm still convinced we'll find a way to lose this", ""),
    ("just heard the news about the takeover, I don't know whether to celebrate or worry, what a day", ""),
]


def main():
    rows = []
    for text, note in ANALYSIS:
        rows.append((text, "analysis", note))
    for text, note in HOT_TAKE:
        rows.append((text, "hot_take", note))
    for text, note in REACTION:
        rows.append((text, "reaction", note))

    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "takes.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["text", "label", "notes"])
        w.writerows(rows)

    # distribution report
    from collections import Counter
    dist = Counter(r[1] for r in rows)
    print(f"Wrote {len(rows)} rows to {out_path}")
    for label in ("analysis", "hot_take", "reaction"):
        n = dist[label]
        print(f"  {label:10s} {n:3d}  ({n / len(rows) * 100:.1f}%)")


if __name__ == "__main__":
    main()
