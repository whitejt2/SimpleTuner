/**
 * Tests for dataset management functionality.
 *
 * Covers dataset CRUD operations, filtering, and search.
 * These tests replace Selenium E2E tests for DatasetManagementTestCase.
 */

// Mock fetch
global.fetch = jest.fn();
const fs = require('fs');
const path = require('path');

// Counter for unique IDs
let datasetIdCounter = 0;

// Create mock datasets module
const createDatasetManager = () => ({
    datasets: [],
    filteredDatasets: [],
    searchQuery: '',
    datasetTypes: ['image', 'video', 'text_embeds', 'conditioning'],
    loading: false,
    error: null,

    addDataset(type) {
        datasetIdCounter++;
        const id = `${type}-${Date.now()}-${datasetIdCounter}`;
        const dataset = {
            id,
            type,
            instance_data_dir: '',
            caption_strategy: 'textfile',
            disabled: false,
        };

        // Add type-specific defaults
        if (type === 'text_embeds') {
            dataset.cache_dir = '{output_dir}/cache/text/{model_family}';
        } else if (type === 'conditioning') {
            dataset.conditioning_type = 'canny';
        }

        this.datasets.push(dataset);
        this.applyFilter();
        return dataset;
    },

    removeDataset(id) {
        const index = this.datasets.findIndex((d) => d.id === id);
        if (index !== -1) {
            this.datasets.splice(index, 1);
            this.applyFilter();
            return true;
        }
        return false;
    },

    getDataset(id) {
        return this.datasets.find((d) => d.id === id);
    },

    updateDataset(id, updates) {
        const dataset = this.getDataset(id);
        if (dataset) {
            Object.assign(dataset, updates);
            return true;
        }
        return false;
    },

    searchDatasets(query) {
        this.searchQuery = query.toLowerCase();
        this.applyFilter();
    },

    clearSearch() {
        this.searchQuery = '';
        this.applyFilter();
    },

    applyFilter() {
        if (!this.searchQuery) {
            this.filteredDatasets = [...this.datasets];
        } else {
            this.filteredDatasets = this.datasets.filter(
                (d) =>
                    d.id.toLowerCase().includes(this.searchQuery) ||
                    d.type.toLowerCase().includes(this.searchQuery)
            );
        }
    },

    getDatasetCount() {
        return this.datasets.length;
    },

    getFilteredCount() {
        return this.filteredDatasets.length;
    },

    toggleDataset(id) {
        const dataset = this.getDataset(id);
        if (dataset) {
            dataset.disabled = !dataset.disabled;
            return true;
        }
        return false;
    },

    getEnabledDatasets() {
        return this.datasets.filter((d) => !d.disabled);
    },

    getDisabledDatasets() {
        return this.datasets.filter((d) => d.disabled);
    },

    validateDataset(dataset) {
        const errors = [];

        if (!dataset.id || dataset.id.trim() === '') {
            errors.push('Dataset ID is required');
        }

        if (!dataset.instance_data_dir && dataset.type !== 'text_embeds') {
            errors.push('Data directory is required');
        }

        return {
            valid: errors.length === 0,
            errors,
        };
    },

    getDatasetsByType(type) {
        return this.datasets.filter((d) => d.type === type);
    },

    normalizeHuggingfaceDataset(dataset) {
        const hf = dataset.huggingface || {};
        return {
            ...dataset,
            dataset_config_name: dataset.dataset_config_name || dataset.dataset_config || hf.dataset_config_name || '',
            streaming: hf.streaming !== undefined ? Boolean(hf.streaming) : Boolean(dataset.streaming),
            streaming_seed: hf.streaming_seed ?? dataset.streaming_seed ?? 0,
            streaming_manifest_path: hf.streaming_manifest_path || dataset.streaming_manifest_path || '',
            streaming_manifest_sample_limit:
                hf.streaming_manifest_sample_limit ?? dataset.streaming_manifest_sample_limit ?? null,
            streaming_manifest_time_limit_seconds:
                hf.streaming_manifest_time_limit_seconds ?? dataset.streaming_manifest_time_limit_seconds ?? null,
            streaming_manifest_refresh:
                hf.streaming_manifest_refresh || dataset.streaming_manifest_refresh || 'if-stale',
        };
    },

    prepareHuggingfaceForSave(dataset) {
        const normalized = this.normalizeHuggingfaceDataset(dataset);
        const huggingface = {
            streaming: normalized.streaming,
            streaming_seed: normalized.streaming_seed,
            streaming_manifest_refresh: normalized.streaming_manifest_refresh,
        };
        if (normalized.dataset_config_name) huggingface.dataset_config_name = normalized.dataset_config_name;
        if (normalized.streaming_manifest_path) {
            huggingface.streaming_manifest_path = normalized.streaming_manifest_path;
        }
        if (normalized.streaming_manifest_sample_limit) {
            huggingface.streaming_manifest_sample_limit = normalized.streaming_manifest_sample_limit;
        }
        if (normalized.streaming_manifest_time_limit_seconds) {
            huggingface.streaming_manifest_time_limit_seconds = normalized.streaming_manifest_time_limit_seconds;
        }
        const { auth_token, dataset_config, dataset_config_name, ...cleaned } = normalized;
        return { ...cleaned, huggingface };
    },

    normalizeSfadDataset(dataset) {
        const normalized = { ...dataset };
        const numberOr = (value, fallback) => {
            const parsed = Number(value);
            return Number.isFinite(parsed) ? parsed : fallback;
        };
        normalized.sfad_caption_dropout_enabled = normalized.sfad_caption_dropout_enabled === true;
        if (normalized.sfad_caption_dropout_enabled && normalized.caption_dropout_probability == null) {
            normalized.caption_dropout_probability = 0;
        }
        normalized.sfad_protected_phrases = String(normalized.sfad_protected_phrases || '');
        normalized.sfad_case_sensitive = normalized.sfad_case_sensitive === true;
        normalized.sfad_p_min = numberOr(normalized.sfad_p_min, 0);
        normalized.sfad_p_max = numberOr(normalized.sfad_p_max, 0.35);
        normalized.sfad_alpha = numberOr(normalized.sfad_alpha, 12);
        normalized.sfad_center = numberOr(normalized.sfad_center, 0.6);
        normalized.sfad_warmup_steps = numberOr(normalized.sfad_warmup_steps, 0);
        normalized.sfad_full_strength_steps = numberOr(normalized.sfad_full_strength_steps, 250);
        normalized.sfad_beta = numberOr(normalized.sfad_beta, 6);
        normalized.sfad_statistics_scope = ['dataset', 'caption'].includes(normalized.sfad_statistics_scope)
            ? normalized.sfad_statistics_scope
            : 'dataset';
        normalized.sfad_variant_count = numberOr(normalized.sfad_variant_count, 4);
        normalized.sfad_seed = numberOr(normalized.sfad_seed, 0);
        normalized.sfad_max_tokens = numberOr(normalized.sfad_max_tokens, 4096);
        normalized.sfad_max_pairs = numberOr(normalized.sfad_max_pairs, 65536);
        normalized._sfadPreviewCaption = String(normalized._sfadPreviewCaption || '');
        normalized._sfadPreviewResult = normalized._sfadPreviewResult || null;
        return normalized;
    },

    prepareSfadForSave(dataset) {
        const normalized = this.normalizeSfadDataset(dataset);
        const cleaned = Object.fromEntries(Object.entries(normalized).filter(([key]) => !key.startsWith('_')));
        const errors = [];
        if (cleaned.sfad_caption_dropout_enabled) {
            if (Number(cleaned.caption_dropout_probability || 0) !== 0) {
                errors.push('Ordinary caption dropout must be zero when sFAD is enabled');
            }
            if (!cleaned.sfad_protected_phrases.trim()) errors.push('At least one protected phrase is required');
            if (cleaned.sfad_p_min < 0 || cleaned.sfad_p_max > 1 || cleaned.sfad_p_min > cleaned.sfad_p_max) {
                errors.push('sFAD probabilities must satisfy 0 <= minimum <= maximum <= 1');
            }
            if (cleaned.sfad_warmup_steps < 0 || cleaned.sfad_full_strength_steps < cleaned.sfad_warmup_steps) {
                errors.push('sFAD full-strength step must be at or after warmup');
            }
            if (cleaned.sfad_variant_count < 1 || cleaned.sfad_variant_count > 64) {
                errors.push('sFAD variant count must be between 1 and 64');
            }
        }
        return errors.length ? { ...cleaned, _validationErrors: errors } : cleaned;
    },

    previewSfadCaption(dataset) {
        const caption = String(dataset._sfadPreviewCaption || '');
        const phrases = String(dataset.sfad_protected_phrases || '')
            .split(/[\n,;]+/)
            .map((phrase) => phrase.trim())
            .filter(Boolean)
            .sort((left, right) => right.length - left.length);
        const normalize = (value) => dataset.sfad_case_sensitive
            ? value.normalize('NFKC')
            : value.normalize('NFKC').toLocaleLowerCase();
        const tokenize = (value) => Array.from(
            normalize(value).matchAll(/[@#]?[\p{L}\p{M}\p{N}_]+(?:['’.-][\p{L}\p{M}\p{N}_]+)*/gu),
            (match) => ({ token: match[0], start: match.index, end: match.index + match[0].length })
        );
        const normalizedCaption = normalize(caption);
        const captionTokens = tokenize(caption);
        const candidates = phrases
            .map((phrase, order) => ({ phrase, order, tokens: tokenize(phrase).map((entry) => entry.token) }))
            .filter((candidate) => candidate.tokens.length > 0)
            .sort((left, right) => right.tokens.length - left.tokens.length || left.order - right.order);
        const matches = [];
        let index = 0;
        while (index < captionTokens.length) {
            const selected = candidates.find((candidate) =>
                candidate.tokens.every((token, offset) => captionTokens[index + offset]?.token === token)
                && candidate.tokens.slice(0, -1).every((_, offset) => /^\s+$/u.test(
                    normalizedCaption.slice(captionTokens[index + offset].end, captionTokens[index + offset + 1].start)
                ))
            );
            if (!selected) {
                index += 1;
                continue;
            }
            matches.push(selected.phrase);
            index += selected.tokens.length;
        }
        return { matches, protectedCount: matches.length };
    },
});

describe('Dataset Management', () => {
    let manager;

    beforeEach(() => {
        manager = createDatasetManager();
    });

    describe('adding datasets', () => {
        test('can add image dataset', () => {
            const dataset = manager.addDataset('image');

            expect(dataset.type).toBe('image');
            expect(manager.getDatasetCount()).toBe(1);
        });

        test('can add video dataset', () => {
            const dataset = manager.addDataset('video');

            expect(dataset.type).toBe('video');
        });

        test('can add text_embeds dataset', () => {
            const dataset = manager.addDataset('text_embeds');

            expect(dataset.type).toBe('text_embeds');
            expect(dataset.cache_dir).toBeDefined();
        });

        test('can add conditioning dataset', () => {
            const dataset = manager.addDataset('conditioning');

            expect(dataset.type).toBe('conditioning');
            expect(dataset.conditioning_type).toBe('canny');
        });

        test('dataset has unique ID', () => {
            const dataset1 = manager.addDataset('image');
            const dataset2 = manager.addDataset('image');

            expect(dataset1.id).not.toBe(dataset2.id);
        });

        test('dataset has default caption_strategy', () => {
            const dataset = manager.addDataset('image');

            expect(dataset.caption_strategy).toBe('textfile');
        });

        test('dataset starts enabled', () => {
            const dataset = manager.addDataset('image');

            expect(dataset.disabled).toBe(false);
        });
    });

    describe('removing datasets', () => {
        test('can remove dataset by ID', () => {
            const dataset = manager.addDataset('image');

            const result = manager.removeDataset(dataset.id);

            expect(result).toBe(true);
            expect(manager.getDatasetCount()).toBe(0);
        });

        test('returns false when removing non-existent dataset', () => {
            const result = manager.removeDataset('non-existent-id');

            expect(result).toBe(false);
        });

        test('only removes specified dataset', () => {
            const dataset1 = manager.addDataset('image');
            const dataset2 = manager.addDataset('video');

            manager.removeDataset(dataset1.id);

            expect(manager.getDatasetCount()).toBe(1);
            expect(manager.getDataset(dataset2.id)).toBeDefined();
        });
    });

    describe('updating datasets', () => {
        test('can update dataset properties', () => {
            const dataset = manager.addDataset('image');

            manager.updateDataset(dataset.id, {
                instance_data_dir: '/path/to/data',
                caption_strategy: 'filename',
            });

            const updated = manager.getDataset(dataset.id);
            expect(updated.instance_data_dir).toBe('/path/to/data');
            expect(updated.caption_strategy).toBe('filename');
        });

        test('returns false when updating non-existent dataset', () => {
            const result = manager.updateDataset('non-existent', { caption_strategy: 'filename' });

            expect(result).toBe(false);
        });
    });

    describe('searching datasets', () => {
        beforeEach(() => {
            manager.addDataset('image');
            manager.addDataset('video');
            manager.addDataset('text_embeds');
        });

        test('search filters by type', () => {
            manager.searchDatasets('image');

            expect(manager.getFilteredCount()).toBe(1);
            expect(manager.filteredDatasets[0].type).toBe('image');
        });

        test('search filters by ID', () => {
            const datasets = manager.datasets;
            const imageDataset = datasets.find((d) => d.type === 'image');

            manager.searchDatasets(imageDataset.id.substring(0, 5));

            expect(manager.getFilteredCount()).toBeGreaterThanOrEqual(1);
        });

        test('search is case-insensitive', () => {
            manager.searchDatasets('IMAGE');

            expect(manager.getFilteredCount()).toBe(1);
        });

        test('clear search shows all datasets', () => {
            manager.searchDatasets('image');
            expect(manager.getFilteredCount()).toBe(1);

            manager.clearSearch();
            expect(manager.getFilteredCount()).toBe(3);
        });

        test('empty search shows all datasets', () => {
            manager.searchDatasets('');

            expect(manager.getFilteredCount()).toBe(3);
        });
    });

    describe('dataset toggling', () => {
        test('can disable dataset', () => {
            const dataset = manager.addDataset('image');

            manager.toggleDataset(dataset.id);

            expect(manager.getDataset(dataset.id).disabled).toBe(true);
        });

        test('can re-enable dataset', () => {
            const dataset = manager.addDataset('image');
            manager.toggleDataset(dataset.id); // disable
            manager.toggleDataset(dataset.id); // re-enable

            expect(manager.getDataset(dataset.id).disabled).toBe(false);
        });

        test('getEnabledDatasets returns only enabled', () => {
            const dataset1 = manager.addDataset('image');
            const dataset2 = manager.addDataset('video');
            manager.toggleDataset(dataset1.id); // disable

            const enabled = manager.getEnabledDatasets();

            expect(enabled.length).toBe(1);
            expect(enabled[0].id).toBe(dataset2.id);
        });

        test('getDisabledDatasets returns only disabled', () => {
            const dataset1 = manager.addDataset('image');
            manager.addDataset('video');
            manager.toggleDataset(dataset1.id); // disable

            const disabled = manager.getDisabledDatasets();

            expect(disabled.length).toBe(1);
            expect(disabled[0].id).toBe(dataset1.id);
        });
    });

    describe('dataset validation', () => {
        test('validates missing ID', () => {
            const dataset = { id: '', type: 'image', instance_data_dir: '/path' };

            const result = manager.validateDataset(dataset);

            expect(result.valid).toBe(false);
            expect(result.errors).toContain('Dataset ID is required');
        });

        test('validates missing data directory for non-text_embeds', () => {
            const dataset = { id: 'test', type: 'image', instance_data_dir: '' };

            const result = manager.validateDataset(dataset);

            expect(result.valid).toBe(false);
            expect(result.errors).toContain('Data directory is required');
        });

        test('text_embeds can have empty data directory', () => {
            const dataset = { id: 'text-cache', type: 'text_embeds', instance_data_dir: '' };

            const result = manager.validateDataset(dataset);

            expect(result.valid).toBe(true);
        });

        test('valid dataset passes validation', () => {
            const dataset = { id: 'test', type: 'image', instance_data_dir: '/path/to/data' };

            const result = manager.validateDataset(dataset);

            expect(result.valid).toBe(true);
            expect(result.errors.length).toBe(0);
        });
    });

    describe('filtering by type', () => {
        beforeEach(() => {
            manager.addDataset('image');
            manager.addDataset('image');
            manager.addDataset('video');
            manager.addDataset('text_embeds');
        });

        test('getDatasetsByType returns correct datasets', () => {
            const images = manager.getDatasetsByType('image');
            const videos = manager.getDatasetsByType('video');

            expect(images.length).toBe(2);
            expect(videos.length).toBe(1);
        });

        test('getDatasetsByType returns empty for no matches', () => {
            const conditioning = manager.getDatasetsByType('conditioning');

            expect(conditioning.length).toBe(0);
        });
    });
});

describe('Dataset Builder View Mode', () => {
    let manager;

    beforeEach(() => {
        manager = createDatasetManager();
    });

    test('can add multiple datasets of same type', () => {
        manager.addDataset('image');
        manager.addDataset('image');
        manager.addDataset('image');

        expect(manager.getDatasetsByType('image').length).toBe(3);
    });

    test('auto text_embeds dataset scenario', () => {
        // Simulate auto-created text embeds
        manager.addDataset('text_embeds');

        // Add user datasets
        manager.addDataset('image');
        manager.addDataset('video');

        expect(manager.getDatasetCount()).toBe(3);
        expect(manager.getDatasetsByType('text_embeds').length).toBe(1);
    });

    describe('bounded Hugging Face streaming', () => {
        test('save and reopen preserve config revision and manifest settings without token', () => {
            const original = {
                id: 'hf-stream',
                type: 'huggingface',
                dataset_type: 'image',
                dataset_name: 'example/images',
                dataset_config_name: 'large',
                revision: 'pinned',
                streaming: true,
                streaming_seed: 17,
                streaming_manifest_path: '/cache/manifest.json',
                streaming_manifest_sample_limit: 25,
                streaming_manifest_time_limit_seconds: 60,
                streaming_manifest_refresh: 'if-stale',
                auth_token: 'hf_must_not_persist',
            };

            const saved = manager.prepareHuggingfaceForSave(original);
            const reopened = manager.normalizeHuggingfaceDataset(saved);

            expect(saved.huggingface.dataset_config_name).toBe('large');
            expect(saved.huggingface.streaming_manifest_sample_limit).toBe(25);
            expect(saved).not.toHaveProperty('auth_token');
            expect(reopened.streaming).toBe(true);
            expect(reopened.revision).toBe('pinned');
            expect(reopened.streaming_manifest_path).toBe('/cache/manifest.json');
        });

        test('trainer source does not forcibly disable streaming and exposes canonical controls', () => {
            const root = path.resolve(__dirname, '..', '..');
            const trainer = fs.readFileSync(path.join(root, 'simpletuner/templates/trainer_htmx.html'), 'utf8');
            const storage = fs.readFileSync(
                path.join(root, 'simpletuner/templates/components/dataloader/sections/storage_body.html'),
                'utf8'
            );

            expect(trainer).not.toContain('dataset.streaming = false;');
            expect(trainer).toContain('huggingface.streaming_manifest_sample_limit');
            expect(storage).toContain('editingDataset.streaming_manifest_refresh');
            expect(storage).toContain('_connectionDetails.streaming_manifest');
        });
    });

    describe('sFAD caption dropout', () => {
        test('save and reopen preserve bounded settings without transient preview text', () => {
            const original = {
                id: 'sfad-data',
                type: 'local',
                dataset_type: 'image',
                instance_data_dir: '/datasets/private',
                caption_dropout_probability: 0,
                sfad_caption_dropout_enabled: true,
                sfad_protected_phrases: 'red fox style\n@person',
                sfad_p_min: 0.05,
                sfad_p_max: 0.4,
                sfad_statistics_scope: 'dataset',
                sfad_variant_count: 6,
                sfad_seed: 19,
                _sfadPreviewCaption: 'private preview caption',
            };

            const saved = manager.prepareSfadForSave(original);
            const reopened = manager.normalizeSfadDataset(saved);

            expect(saved.sfad_caption_dropout_enabled).toBe(true);
            expect(saved.sfad_variant_count).toBe(6);
            expect(saved).not.toHaveProperty('_sfadPreviewCaption');
            expect(JSON.stringify(saved)).not.toContain('private preview caption');
            expect(reopened.sfad_protected_phrases).toBe('red fox style\n@person');
        });

        test('validation rejects ordinary dropout conflicts and preview uses longest phrase', () => {
            const dataset = manager.normalizeSfadDataset({
                sfad_caption_dropout_enabled: true,
                caption_dropout_probability: 0.1,
                sfad_protected_phrases: 'red\nred fox\nred fox style',
                sfad_p_min: 0,
                sfad_p_max: 0.35,
                sfad_warmup_steps: 0,
                sfad_full_strength_steps: 250,
                sfad_variant_count: 4,
                _sfadPreviewCaption: 'portrait of RED FOX STYLE beside red fox in infrared light',
            });

            const result = manager.prepareSfadForSave(dataset);
            const preview = manager.previewSfadCaption(dataset);

            expect(result._validationErrors).toContain('Ordinary caption dropout must be zero when sFAD is enabled');
            expect(preview.matches).toEqual(['red fox style', 'red fox']);
            expect(JSON.stringify(preview)).not.toContain(dataset._sfadPreviewCaption);
        });

        test('enabled defaults override ordinary dropout and preview observes token boundaries', () => {
            const dataset = manager.normalizeSfadDataset({
                sfad_caption_dropout_enabled: true,
                sfad_protected_phrases: 'red',
                _sfadPreviewCaption: 'infrared portrait',
            });

            expect(dataset.caption_dropout_probability).toBe(0);
            expect(manager.previewSfadCaption(dataset).matches).toEqual([]);
            dataset.sfad_protected_phrases = 'red fox';
            dataset._sfadPreviewCaption = 'red,fox portrait';
            expect(manager.previewSfadCaption(dataset).matches).toEqual([]);
        });

        test('trainer and dataset templates expose canonical controls and private preview', () => {
            const root = path.resolve(__dirname, '..', '..');
            const trainer = fs.readFileSync(path.join(root, 'simpletuner/templates/trainer_htmx.html'), 'utf8');
            const captions = fs.readFileSync(
                path.join(root, 'simpletuner/templates/components/dataloader/sections/captions_body.html'),
                'utf8'
            );
            const component = fs.readFileSync(
                path.join(root, 'simpletuner/static/js/dataloader-section-component.js'),
                'utf8'
            );

            expect(trainer).toContain('sfad_statistics_scope');
            expect(captions).toContain('editingDataset.sfad_caption_dropout_enabled');
            expect(captions).toContain('editingDataset._sfadPreviewCaption');
            expect(component).toContain('previewSfadCaption(dataset)');
        });
    });
});
