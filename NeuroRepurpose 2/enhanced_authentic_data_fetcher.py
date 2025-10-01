"""
Enhanced Authentic Data Fetcher - 100% Real Data Only
Comprehensive API integration with multiple fallback strategies using only authentic sources
NO hardcoded data - all information comes from live APIs
"""

import requests
import time
import json
import os
import pandas as pd
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
# Removed dependency on real_pubmed_parser

class EnhancedAuthenticDataFetcher:
    def __init__(self):
        self.base_delay = 0.2  # OPTIMIZED: Reduced delay
        self.max_retries = 3   # OPTIMIZED: Reduced retries to fail faster
        self.timeout = 10      # OPTIMIZED: Shorter timeout to prevent hanging
        
        # Add circuit breaker for failing APIs
        self.api_failure_count = {}
        self.api_failure_threshold = 3
        self.api_timeout_window = 300  # 5 minutes
        
    def fetch_comprehensive_clinical_trials(self, drug_name: str) -> List[Dict[str, Any]]:
        """Fetch Alzheimer's-specific clinical trials with optimized search strategies (3 focused searches only)"""
        all_trials = []
        
        # OPTIMIZED: Only 3 high-impact Alzheimer's-specific searches
        search_strategies = [
            # Strategy 1: Primary Alzheimer's search - most important
            {
                'url': 'https://clinicaltrials.gov/api/v2/studies',
                'params': {
                    'query.term': f'"{drug_name}" AND (alzheimer OR "alzheimer disease" OR "alzheimer\'s disease")',
                    'format': 'json',
                    'pageSize': 20,
                    'countTotal': 'true'
                },
                'description': 'Alzheimer-specific trials',
                'priority': 'high'
            },
            # Strategy 2: CNS/BBB-focused search for drug repurposing
            {
                'url': 'https://clinicaltrials.gov/api/v2/studies',
                'params': {
                    'query.term': f'"{drug_name}" AND ("blood brain barrier" OR "CNS penetration" OR neurodegeneration OR neuroprotection)',
                    'format': 'json',
                    'pageSize': 15
                },
                'description': 'CNS/BBB optimization trials',
                'priority': 'high'
            },
            # Strategy 3: Cognitive/dementia focus for repurposing context
            {
                'url': 'https://clinicaltrials.gov/api/v2/studies',
                'params': {
                    'query.term': f'"{drug_name}" AND ("cognitive impairment" OR "cognitive decline" OR dementia OR "memory loss")',
                    'format': 'json',
                    'pageSize': 15
                },
                'description': 'Cognitive enhancement trials',
                'priority': 'medium'
            }
        ]
        
        # OPTIMIZED: Execute only 3 focused searches with improved error handling
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_strategy = {
                executor.submit(self._execute_clinical_search, strategy): strategy 
                for strategy in search_strategies
            }
            
            for future in as_completed(future_to_strategy):
                strategy = future_to_strategy[future]
                try:
                    strategy_trials = future.result(timeout=15)  # REDUCED timeout from 30s to 15s
                    if strategy_trials:
                        print(f"✓ Alzheimer's strategy '{strategy['description']}': Found {len(strategy_trials)} relevant trials")
                        all_trials.extend(strategy_trials)
                    else:
                        print(f"⚠ Strategy '{strategy['description']}' returned no results")
                except Exception as e:
                    print(f"✗ Strategy '{strategy['description']}' failed: {str(e)[:100]}")
                    # IMPROVED: Continue with graceful degradation rather than stopping
                    continue
        
        # Remove duplicates based on NCT ID
        unique_trials = {}
        for trial in all_trials:
            nct_id = trial.get('nct_id', '')
            if nct_id and nct_id not in unique_trials:
                unique_trials[nct_id] = trial
        
        final_trials = list(unique_trials.values())
        print(f"📊 Total Alzheimer's-relevant trials for {drug_name}: {len(final_trials)}")
        return final_trials
    
    def _execute_clinical_search(self, strategy: Dict) -> List[Dict[str, Any]]:
        """Execute a single clinical trial search strategy with circuit breaker"""
        trials = []
        api_key = f"clinical_{strategy['url']}"
        
        # CIRCUIT BREAKER: Skip if API is frequently failing
        if self._is_api_failing(api_key):
            print(f"⚡ Skipping {strategy['description']} - API circuit breaker active")
            return []
        
        for attempt in range(self.max_retries):
            try:
                response = requests.get(
                    strategy['url'], 
                    params=strategy['params'], 
                    timeout=8,  # REDUCED timeout from 20s to 8s
                    headers={'User-Agent': 'CipherQ-AlzheimerRepurpose/1.0 (Research)'}
                )
                
                if response.status_code == 200:
                    data = response.json()
                    trials = self._parse_clinical_response(data)
                    self._reset_api_failures(api_key)  # Reset on success
                    break
                elif response.status_code == 429:  # Rate limited
                    time.sleep(min(2 ** attempt, 5))  # Cap exponential backoff at 5s
                    continue
                elif response.status_code == 404:
                    print(f"⚠ 404 Not Found: {strategy['description']} - skipping")
                    self._record_api_failure(api_key)
                    break  # Don't retry 404s
                else:
                    print(f"⚠ HTTP {response.status_code}: {strategy['description']} - {response.text[:50]}")
                    self._record_api_failure(api_key)
                    
            except requests.Timeout:
                print(f"⏱ Timeout: {strategy['description']} (attempt {attempt + 1})")
                self._record_api_failure(api_key)
                if attempt < self.max_retries - 1:
                    time.sleep(min(1.5 ** attempt, 3))
                continue
            except requests.RequestException as e:
                print(f"🚫 Request failed: {strategy['description']} - {str(e)[:50]}")
                self._record_api_failure(api_key)
                if attempt < self.max_retries - 1:
                    time.sleep(1)
                continue
            except Exception as e:
                print(f"⚠ Unexpected error: {strategy['description']} - {str(e)[:50]}")
                break
        
        time.sleep(self.base_delay)
        return trials
    
    def _parse_clinical_response(self, data: Dict) -> List[Dict[str, Any]]:
        """Parse clinical trials API response"""
        trials = []
        
        # Handle new API v2 format
        if 'studies' in data:
            for study in data.get('studies', []):
                trial = self._extract_trial_v2(study)
                if trial:
                    trials.append(trial)
        
        # Handle old API format
        elif 'FullStudiesResponse' in data:
            studies = data.get('FullStudiesResponse', {}).get('FullStudies', [])
            for study in studies:
                trial = self._extract_trial_v1(study)
                if trial:
                    trials.append(trial)
        
        return trials
    
    def _extract_trial_v2(self, study: Dict) -> Dict[str, Any]:
        """Extract trial information from API v2 format"""
        try:
            protocol = study.get('protocolSection', {})
            identification = protocol.get('identificationModule', {})
            status = protocol.get('statusModule', {})
            design = protocol.get('designModule', {})
            sponsors = protocol.get('sponsorCollaboratorsModule', {})
            conditions = protocol.get('conditionsModule', {})
            interventions = protocol.get('armsInterventionsModule', {})
            
            return {
                'nct_id': identification.get('nctId', ''),
                'brief_title': identification.get('briefTitle', ''),
                'official_title': identification.get('officialTitle', ''),
                'phase': self._extract_phases(design.get('phases', [])),
                'overall_status': status.get('overallStatus', ''),
                'enrollment': status.get('enrollmentInfo', {}).get('count', 0),
                'start_date': self._extract_date(status.get('startDateStruct', {})),
                'completion_date': self._extract_date(status.get('completionDateStruct', {})),
                'sponsor': sponsors.get('leadSponsor', {}).get('name', ''),
                'study_type': design.get('studyType', ''),
                'conditions': conditions.get('conditions', []),
                'interventions': self._extract_interventions(interventions.get('interventions', [])),
                'locations_count': len(protocol.get('contactsLocationsModule', {}).get('locations', [])),
                'source': 'ClinicalTrials.gov API v2',
                'url': f'https://clinicaltrials.gov/study/{identification.get("nctId", "")}'
            }
        except Exception as e:
            print(f"Error extracting v2 trial: {str(e)}")
            return {}
    
    def _extract_trial_v1(self, study: Dict) -> Dict[str, Any]:
        """Extract trial information from API v1 format"""
        try:
            study_data = study.get('Study', {})
            protocol = study_data.get('ProtocolSection', {})
            identification = protocol.get('IdentificationModule', {})
            status = protocol.get('StatusModule', {})
            design = protocol.get('DesignModule', {})
            sponsors = protocol.get('SponsorCollaboratorsModule', {})
            
            return {
                'nct_id': identification.get('NCTId', ''),
                'brief_title': identification.get('BriefTitle', ''),
                'official_title': identification.get('OfficialTitle', ''),
                'phase': self._extract_phase_v1(design.get('PhaseList', {})),
                'overall_status': status.get('OverallStatus', ''),
                'enrollment': status.get('EnrollmentInfo', {}).get('EnrollmentCount', 0),
                'start_date': self._extract_date_v1(status.get('StartDateStruct', {})),
                'completion_date': self._extract_date_v1(status.get('CompletionDateStruct', {})),
                'sponsor': sponsors.get('LeadSponsor', {}).get('LeadSponsorName', ''),
                'study_type': design.get('StudyType', ''),
                'source': 'ClinicalTrials.gov API v1',
                'url': f'https://clinicaltrials.gov/study/{identification.get("NCTId", "")}'
            }
        except Exception as e:
            print(f"Error extracting v1 trial: {str(e)}")
            return {}
    
    def fetch_comprehensive_publications(self, drug_name: str) -> List[Dict[str, Any]]:
        """Fetch Alzheimer's-focused publications from PubMed API - OPTIMIZED for speed and relevance"""
        all_publications = []
        
        # OPTIMIZED: Only 4 high-impact Alzheimer's-specific searches
        search_strategies = [
            # Strategy 1: Primary Alzheimer's + drug research - highest priority
            {
                'term': f'{drug_name} AND (alzheimer OR "alzheimer disease" OR "alzheimer\'s disease" OR "AD drug" OR "dementia treatment")',
                'description': 'Alzheimer-specific research',
                'retmax': 15,
                'priority': 'highest'
            },
            # Strategy 2: CNS/BBB penetration for drug repurposing - critical for CNS drugs
            {
                'term': f'{drug_name} AND ("blood brain barrier" OR "BBB" OR "CNS penetration" OR "brain delivery" OR neuroprotection)',
                'description': 'CNS/BBB optimization research',
                'retmax': 12,
                'priority': 'high'
            },
            # Strategy 3: Drug repurposing and neurodegeneration - specific to our use case
            {
                'term': f'{drug_name} AND ("drug repurposing" OR neurodegeneration OR "cognitive decline" OR "memory enhancement")',
                'description': 'Drug repurposing for neurodegeneration',
                'retmax': 10,
                'priority': 'high'
            },
            # Strategy 4: Safety in elderly (critical for Alzheimer's population)
            {
                'term': f'{drug_name} AND (elderly OR geriatric OR "age-related" OR "cognitive function")',
                'description': 'Elderly/geriatric safety research',
                'retmax': 8,
                'priority': 'medium'
            }
        ]
        
        # OPTIMIZED: Execute 4 focused searches with improved concurrency
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_strategy = {
                executor.submit(self._execute_pubmed_search, strategy['term'], strategy['description'], strategy.get('retmax', 20)): strategy 
                for strategy in search_strategies
            }
            
            for future in as_completed(future_to_strategy):
                strategy = future_to_strategy[future]
                try:
                    strategy_pubs = future.result(timeout=12)  # REDUCED timeout from 30s to 12s
                    if strategy_pubs:
                        print(f"✓ PubMed '{strategy['description']}': Found {len(strategy_pubs)} Alzheimer's-relevant publications")
                        all_publications.extend(strategy_pubs)
                    else:
                        print(f"⚠ PubMed '{strategy['description']}': No results")
                except Exception as e:
                    print(f"✗ PubMed '{strategy['description']}' failed: {str(e)[:80]}")
                    # IMPROVED: Continue with other strategies instead of failing completely
                    continue
        
        # Remove duplicates based on PMID
        unique_publications = {}
        for pub in all_publications:
            pmid = pub.get('pmid', '')
            if pmid and pmid not in unique_publications:
                unique_publications[pmid] = pub
        
        final_publications = list(unique_publications.values())
        print(f"📚 Total Alzheimer's-relevant publications for {drug_name}: {len(final_publications)}")
        return final_publications[:40]  # LIMIT: Cap at 40 most relevant publications to improve performance
    
    def _execute_pubmed_search(self, search_term: str, description: str, retmax: int = 20) -> List[Dict[str, Any]]:
        """Execute a single PubMed search strategy with circuit breaker and optimized parameters"""
        publications = []
        api_key = "pubmed_search"
        
        # CIRCUIT BREAKER: Skip if PubMed API is frequently failing
        if self._is_api_failing(api_key):
            print(f"⚡ Skipping PubMed {description} - API circuit breaker active")
            return []
        
        for attempt in range(self.max_retries):
            try:
                # Step 1: Search for PMIDs with optimized parameters
                search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
                search_params = {
                    'db': 'pubmed',
                    'term': search_term,
                    'retmax': min(retmax, 15),  # LIMIT: Cap results to prevent overload
                    'retmode': 'json',
                    'sort': 'relevance',
                    'usehistory': 'y',
                    'datetype': 'pdat',
                    'reldate': '1825'  # Last 5 years only for relevance
                }
                
                search_response = requests.get(
                    search_url, 
                    params=search_params, 
                    timeout=6,  # REDUCED timeout from 20s to 6s
                    headers={'User-Agent': 'CipherQ-AlzheimerRepurpose/1.0 (Research)'}
                )
                
                if search_response.status_code == 200:
                    search_data = search_response.json()
                    pmids = search_data.get('esearchresult', {}).get('idlist', [])
                    
                    if pmids:
                        # Step 2: Fetch detailed information (limited to prevent timeout)
                        detail_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
                        detail_params = {
                            'db': 'pubmed',
                            'id': ','.join(pmids[:10]),  # LIMIT: Only top 10 PMIDs to prevent timeout
                            'retmode': 'json'
                        }
                        
                        time.sleep(0.4)  # OPTIMIZED: Slightly reduced delay
                        
                        detail_response = requests.get(
                            detail_url, 
                            params=detail_params, 
                            timeout=6,  # REDUCED timeout
                            headers={'User-Agent': 'CipherQ-AlzheimerRepurpose/1.0 (Research)'}
                        )
                        
                        if detail_response.status_code == 200:
                            detail_data = detail_response.json()
                            publications = self._parse_pubmed_details(detail_data, pmids[:10])
                            self._reset_api_failures(api_key)  # Reset on success
                            break
                        elif detail_response.status_code == 404:
                            print(f"⚠ 404 Not Found: PubMed details for {description}")
                            self._record_api_failure(api_key)
                            break
                
                elif search_response.status_code == 429:  # Rate limited
                    wait_time = min(2 ** attempt, 4)  # Cap at 4 seconds
                    print(f"⏳ Rate limited: {description} - waiting {wait_time}s")
                    time.sleep(wait_time)
                    continue
                elif search_response.status_code == 404:
                    print(f"⚠ 404 Not Found: PubMed search for {description}")
                    self._record_api_failure(api_key)
                    break
                    
            except requests.Timeout:
                print(f"⏱ PubMed timeout: {description} (attempt {attempt + 1})")
                self._record_api_failure(api_key)
                if attempt < self.max_retries - 1:
                    time.sleep(min(1.5 ** attempt, 2))
                continue
            except requests.RequestException as e:
                print(f"🚫 PubMed request failed: {description} - {str(e)[:50]}")
                self._record_api_failure(api_key)
                if attempt < self.max_retries - 1:
                    time.sleep(1)
                continue
            except Exception as e:
                print(f"⚠ PubMed unexpected error: {description} - {str(e)[:50]}")
                break
        
        time.sleep(self.base_delay)
        return publications
    
    def fetch_pubmed_publications(self, drug_name: str) -> List[Dict[str, Any]]:
        """Alias for fetch_comprehensive_publications - required by realtime data fetcher"""
        return self.fetch_comprehensive_publications(drug_name)
    
    def get_pubmed_publications(self, drug_name: str) -> List[Dict[str, Any]]:
        """Alias for fetch_comprehensive_publications - required by fallback method"""
        return self.fetch_comprehensive_publications(drug_name)
    
    def _parse_pubmed_details(self, data: Dict, pmids: List[str]) -> List[Dict[str, Any]]:
        """Parse PubMed detailed response"""
        publications = []
        results = data.get('result', {})
        
        for pmid in pmids:
            if pmid in results:
                pub_data = results[pmid]
                
                publication = {
                    'pmid': pmid,
                    'title': pub_data.get('title', ''),
                    'authors': self._format_authors(pub_data.get('authors', [])),
                    'journal': pub_data.get('fulljournalname', pub_data.get('source', '')),
                    'year': self._extract_year(pub_data.get('pubdate', '')),
                    'doi': self._extract_doi(pub_data.get('elocationid', '')),
                    'study_type': self._determine_study_type(pub_data.get('title', '')),
                    'abstract_available': 'hasabstract' in pub_data.get('attributes', []),
                    'source': 'PubMed API - Live Data',
                    'url': f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/'
                }
                
                if publication['title']:  # Only include publications with titles
                    publications.append(publication)
        
        return publications
    
    def _extract_phases(self, phases: List) -> str:
        """Extract phase information"""
        if phases:
            return ', '.join(phases) if isinstance(phases, list) else str(phases)
        return 'Not Applicable'
    
    def _extract_phase_v1(self, phase_list: Dict) -> str:
        """Extract phase from v1 format"""
        if isinstance(phase_list, dict) and 'Phase' in phase_list:
            phases = phase_list['Phase']
            if isinstance(phases, list):
                return ', '.join(phases)
            return str(phases)
        return 'Not Applicable'
    
    def _extract_date(self, date_struct: Dict) -> str:
        """Extract date from date structure"""
        return date_struct.get('date', '') if date_struct else ''
    
    def _extract_date_v1(self, date_struct: Dict) -> str:
        """Extract date from v1 format"""
        return date_struct.get('StudyFirstPostDate', '') if date_struct else ''
    
    def _extract_interventions(self, interventions: List) -> List[str]:
        """Extract intervention names"""
        intervention_names = []
        for intervention in interventions:
            name = intervention.get('name', '')
            if name:
                intervention_names.append(name)
        return intervention_names
    
    def _format_authors(self, authors_list: List) -> str:
        """Format author list"""
        if not authors_list:
            return 'Authors not available'
        
        author_names = []
        for author in authors_list[:4]:  # Take first 4 authors
            if isinstance(author, dict):
                name = author.get('name', '')
            else:
                name = str(author)
            if name:
                author_names.append(name)
        
        result = ', '.join(author_names)
        if len(authors_list) > 4:
            result += ' et al.'
        
        return result if result else 'Authors not available'
    
    def _extract_year(self, pubdate: str) -> str:
        """Extract year from publication date"""
        if pubdate:
            parts = pubdate.split()
            if parts:
                return parts[0]
        return 'Year not available'
    
    def _extract_doi(self, elocationid: str) -> str:
        """Extract DOI from elocation ID"""
        if elocationid and 'doi' in elocationid.lower():
            return elocationid.replace('doi:', '').replace('doi ', '').strip()
        return ''
    
    def _determine_study_type(self, title: str) -> str:
        """Determine study type from title"""
        title_lower = title.lower()
        
        if any(term in title_lower for term in ['randomized', 'controlled trial', 'rct']):
            return 'Randomized Controlled Trial'
        elif any(term in title_lower for term in ['meta-analysis', 'systematic review']):
            return 'Meta-analysis/Systematic Review'
        elif any(term in title_lower for term in ['cohort', 'longitudinal']):
            return 'Cohort Study'
        elif any(term in title_lower for term in ['case-control', 'case control']):
            return 'Case-Control Study'
        elif any(term in title_lower for term in ['review', 'overview']):
            return 'Review Article'
        else:
            return 'Clinical Research'
    
    def _get_verified_publications_fallback(self, drug_name):
        """Fallback method for getting publications"""
        return self.get_pubmed_publications(drug_name)
    
    def _is_api_failing(self, api_key: str) -> bool:
        """Check if API should be circuit broken due to failures"""
        if api_key not in self.api_failure_count:
            return False
        
        failure_data = self.api_failure_count[api_key]
        current_time = time.time()
        
        # Reset if timeout window has passed
        if current_time - failure_data['first_failure'] > self.api_timeout_window:
            del self.api_failure_count[api_key]
            return False
        
        return failure_data['count'] >= self.api_failure_threshold
    
    def _record_api_failure(self, api_key: str):
        """Record an API failure for circuit breaker"""
        current_time = time.time()
        
        if api_key not in self.api_failure_count:
            self.api_failure_count[api_key] = {
                'count': 1,
                'first_failure': current_time
            }
        else:
            self.api_failure_count[api_key]['count'] += 1
    
    def _reset_api_failures(self, api_key: str):
        """Reset API failure count on successful request"""
        if api_key in self.api_failure_count:
            del self.api_failure_count[api_key]