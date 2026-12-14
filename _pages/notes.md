---
layout: default
permalink: /notes/
title: notes
seo_title: "Notes on ML Courses and Lectures | Rohit Bandaru"
description: "Notes from courses and lecture series on deep reinforcement learning, flow matching and diffusion models, neuroscience, PyTorch, and ML divergences."
nav: true
---

# Notes

Study notes from courses and lecture series, shared to help others learn from the same resources.

{% assign notes = site.notes | sort: 'date' | reverse %}

<ul class="post-list notes-list">
  {% for note in notes %}
    <li class="post-item">
      <div class="post-item-body">
        <h2 class="post-item-title"><a href="{{ note.url | relative_url }}">{{ note.title }}</a></h2>
        {% if note.description %}<p class="post-item-desc">{{ note.description }}</p>{% endif %}
        <p class="post-meta"><time datetime="{{ note.date | date_to_xmlschema }}">{{ note.date | date: '%B %Y' }}</time></p>
      </div>
    </li>
  {% endfor %}
</ul>
