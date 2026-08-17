(function (global) {
    'use strict';

    function selectCard(root, slug) {
        if (!root) return null;
        let selected = null;
        root.querySelectorAll('[data-project-card="true"]').forEach((card) => {
            const active = card.dataset.projectSlug === slug;
            card.classList.toggle('active', active);
            card.setAttribute('aria-selected', active ? 'true' : 'false');
            if (active) selected = card;
        });
        return selected;
    }

    function enforceSingleDetail(target) {
        if (!target) return null;
        const details = Array.from(target.querySelectorAll('[data-project-detail="true"]'));
        const newest = details.at(-1) || null;
        details.slice(0, -1).forEach((detail) => detail.remove());
        return newest;
    }

    function buildProjectUrl(slug, currentLocation) {
        const url = new URL(currentLocation, 'http://localhost');
        url.pathname = '/web/trainer';
        url.search = '';
        url.searchParams.set('project', slug);
        url.hash = 'projects';
        return `${url.pathname}${url.search}${url.hash}`;
    }

    function projectSlugFromLocation(currentLocation) {
        const url = new URL(currentLocation, 'http://localhost');
        return url.searchParams.get('project');
    }

    function configureTarget(detail) {
        return detail?.querySelector('[data-project-configure="true"]')?.getAttribute('href') || null;
    }

    function bind(root, environment = {}) {
        const historyApi = environment.history || global.history;
        const locationApi = environment.location || global.location;
        let selected = projectSlugFromLocation(locationApi.href);

        const onClick = (event) => {
            const card = event.target.closest('[data-project-card="true"]');
            if (!card || !root.contains(card)) return;
            selected = card.dataset.projectSlug;
            selectCard(root, selected);
            historyApi?.pushState?.({}, '', buildProjectUrl(selected, locationApi.href));
        };
        root.addEventListener('click', onClick);

        const initial = selectCard(root, selected) || root.querySelector('[data-project-card="true"]');
        if (initial && !selected) {
            selected = initial.dataset.projectSlug;
            selectCard(root, selected);
        }

        return {
            selectedSlug: () => selected,
            destroy: () => root.removeEventListener('click', onClick),
        };
    }

    function initialize(root) {
        if (!root || root.dataset.projectsBound === 'true') return null;
        global.htmx?.process?.(root);
        root.dataset.projectsBound = 'true';
        const controller = bind(root);
        const linkedSlug = projectSlugFromLocation(global.location.href);
        if (linkedSlug) {
            const card = selectCard(root, linkedSlug);
            if (card && global.htmx) global.htmx.trigger(card, 'click');
        }
        return controller;
    }

    const api = {
        bind,
        buildProjectUrl,
        configureTarget,
        enforceSingleDetail,
        initialize,
        projectSlugFromLocation,
        selectCard,
    };

    global.ExperimentalProjects = api;
    if (typeof module !== 'undefined' && module.exports) module.exports = api;

    if (global.document) {
        global.document.addEventListener('DOMContentLoaded', () => {
            global.document.querySelectorAll('[data-projects-catalog="true"]').forEach(initialize);
        });
        global.document.addEventListener('htmx:afterSwap', (event) => {
            const target = event.detail?.target;
            if (target?.id === 'experimental-project-detail') enforceSingleDetail(target);
            const scope = target || global.document;
            if (scope.matches?.('[data-projects-catalog="true"]')) initialize(scope);
            scope.querySelectorAll?.('[data-projects-catalog="true"]').forEach(initialize);
        });
    }
})(typeof window !== 'undefined' ? window : globalThis);
