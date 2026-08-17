/** @jest-environment jsdom */

const projects = require('../../simpletuner/static/js/modules/experimental-projects.js');

const renderFixture = () => {
    document.body.innerHTML = `
        <div data-projects-catalog="true">
            <div data-projects-list="true">
                <button data-project-card="true" data-project-slug="cradio-repa" aria-selected="false"></button>
                <button data-project-card="true" data-project-slug="sapiens2-identity" aria-selected="false"></button>
            </div>
            <div id="experimental-project-detail">
                <article data-project-detail="true" data-project-slug="cradio-repa">
                    <a data-project-configure="true" href="/web/trainer?field=crepa_enabled#training">Configure</a>
                </article>
            </div>
        </div>`;
};

describe('Experimental Projects interactions', () => {
    beforeEach(renderFixture);

    test('selecting a card leaves exactly one selected card', () => {
        const root = document.querySelector('[data-projects-catalog="true"]');

        projects.selectCard(root, 'sapiens2-identity');

        const selected = root.querySelectorAll('[data-project-card][aria-selected="true"]');
        expect(selected).toHaveLength(1);
        expect(selected[0].dataset.projectSlug).toBe('sapiens2-identity');
        expect(selected[0].classList.contains('active')).toBe(true);
    });

    test('detail guard retains only the newest detail panel', () => {
        const target = document.getElementById('experimental-project-detail');
        target.insertAdjacentHTML(
            'beforeend',
            '<article data-project-detail="true" data-project-slug="sapiens2-identity"></article>',
        );

        projects.enforceSingleDetail(target);

        const details = target.querySelectorAll('[data-project-detail="true"]');
        expect(details).toHaveLength(1);
        expect(details[0].dataset.projectSlug).toBe('sapiens2-identity');
    });

    test('project history URL and deep-link parsing preserve the Projects tab', () => {
        const url = projects.buildProjectUrl('sapiens2-identity', 'http://localhost/web/trainer#projects');

        expect(url).toBe('/web/trainer?project=sapiens2-identity#projects');
        expect(projects.projectSlugFromLocation(`http://localhost${url}`)).toBe('sapiens2-identity');
    });

    test('canonical configure target comes from the rendered detail link', () => {
        const detail = document.querySelector('[data-project-detail="true"]');

        expect(projects.configureTarget(detail)).toBe('/web/trainer?field=crepa_enabled#training');
    });

    test('delegated card click selects the card and records browser history', () => {
        const root = document.querySelector('[data-projects-catalog="true"]');
        const history = { pushState: jest.fn() };
        const controller = projects.bind(root, {
            history,
            location: { href: 'http://localhost/web/trainer#projects' },
        });

        root.querySelector('[data-project-slug="sapiens2-identity"]').click();

        expect(history.pushState).toHaveBeenCalledWith(
            {},
            '',
            '/web/trainer?project=sapiens2-identity#projects',
        );
        expect(controller.selectedSlug()).toBe('sapiens2-identity');
    });

    test('initialization processes cards inserted by a trainer tab swap', () => {
        const root = document.querySelector('[data-projects-catalog="true"]');
        window.htmx = { process: jest.fn(), trigger: jest.fn() };

        projects.initialize(root);

        expect(window.htmx.process).toHaveBeenCalledWith(root);
    });
});
