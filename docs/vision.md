# Where Shanidar is going

This page is about **goals**. Nothing here is a promise or has a date. What works today is in the
[README](../README.md#what-works-today).

**The idea:** AI shouldn't only be something you rent from far away. A group of people should be able to run it on their own computers,
and one day train it for what they need, in their own language.

| | Today | Goal |
| --- | --- | --- |
| **Run** | Open models on your own PC or a group's PCs, tested on Windows, Linux and GitHub's Macs | More hardware: ARM computers, AMD and Intel graphics, real Macs |
| **Code** | `shanidar code`, a small terminal assistant that asks before every change | An assistant you'd choose for daily work, with models that run on your own PC |
| **Train** | Small training examples in Labs, one PC for each run, continued on another PC if one goes offline | Teach an open model your subject, on computers your group already has |
| **Speak** | Nothing yet | Speech recognition, and later voice assistants, for languages that big companies serve badly. Kurdish first |
| **Phones** | The web page works on a phone | A phone app |

## Your own specialised model

The biggest model isn't always the one you need. Teaching an existing small open model something new ("fine-tuning") needs far less
than training one from nothing. The goal: bring your own material, choose an open model, train it on a computer in your group, and see with a
fixed test whether it really got better.

## Voice, for any language

Speech recognition works well for a few big languages. We want people to be able to build it for their own.

- **Kurdish is first, not the only one.** Any community can choose its language.
- **We start with what exists.** [Mozilla Common Voice](https://commonvoice.mozilla.org) already collects spoken sentences in many languages,
  Kurdish among them, and researchers have trained Kurdish models. We don't want to ask people for the same recordings twice.
- **Then we repair it.** More hours don't help if the words are wrong. The maintainer listened to open Kurdish recordings and heard many mistakes, and it
  isn't clear who will fix them. So checking and correcting recordings matters as much as making new ones, and it may as well be us.
- **Then we fill the gaps.** You would see a sentence, read it aloud, and others would check it. Everyday rooms and ordinary microphones are fine, because a
  model has to work there too. The words must still be clear.
- **A voice is personal.** So the rules in the next section come before the first recording.

## Shanidar's own models

One day we want models of our own that are good at one thing each, for example coding or listening. They would start from an open model, whose
makers we name, and learn from examples that people **chose** to give.

The rules for any donated data:

1. **Never by default.** Your chats, files, code and voice are not training data. Giving something is a separate choice, one purpose at a time.
2. **You see exactly what you give** before it is sent.
3. **You can take it back.** It leaves the collection and every later training. We'll say plainly that a model that is already trained can't forget it.
4. **Only what is yours to give:** no passwords or keys, no other people's private data, no code you have no right to share.
5. **Adults only for voice,** until we have a proper way to ask parents.
6. **Private data trains only on trusted computers,** never on a stranger's.
7. **Everything is documented:** where the data came from, its licence, what the model is bad at, and how it was tested.

These rules are a draft. Help us improve them in the issues.

## Saying thank you: credits

People who share their computer already collect credits for useful, checked work (the amounts are placeholders). The goal is that **every useful contribution
counts**, not only a graphics card: reading sentences, checking other people's recordings, or giving coding examples, one day also from a phone.
This kind of data is hard to get, and someone without a fast PC can help just as much.

What we want to keep:

- Credits are for using Shanidar's services. They are not money, not a cryptocurrency, and can't be cashed out or traded.
- Only work that others have checked counts, so that quality pays and quantity doesn't.
- Nobody has to give data to use Shanidar, and taking your data back is never punished.
- What a contribution is worth, and what credits are for, isn't decided yet.

## How to help

You don't have to be a programmer. Look at the open issues for
[hardware](https://github.com/peshawa65/shanidar/labels/hardware), [training](https://github.com/peshawa65/shanidar/labels/training),
[voice](https://github.com/peshawa65/shanidar/labels/voice) and the
[coding assistant](https://github.com/peshawa65/shanidar/labels/coding%20assistant), or start with a
[good first issue](https://github.com/peshawa65/shanidar/labels/good%20first%20issue).
